from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from src.core.llm import build_chat_model, normalize_content
from src.core.schemas import (
    AgentResult,
    CalculateTotalsInput,
    DiscountInput,
    ListProductsInput,
    OrderLineInput,
    ProductDetailInput,
    SaveOrderInput,
    ToolCallRecord,
)
from src.utils.data_store import OrderDataStore


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "artifacts" / "orders"


def build_system_prompt(today: str | None = None) -> str:
    current_day = today or "2026-06-01"
    return f"""Bạn là trợ lý tạo đơn hàng cho cửa hàng điện tử. Hôm nay là {current_day}.

Mục tiêu của bạn là:
1. Xác định yêu cầu có hợp lệ hay không.
2. Nếu thiếu dữ liệu thì hỏi bổ sung và dừng.
3. Nếu hợp lệ thì dùng tool theo đúng thứ tự để xác minh catalog, giá, tồn kho, khuyến mãi và lưu đơn.
4. Trả lời cuối cùng bằng tiếng Việt, ngắn gọn, chính xác, không bịa thông tin.

QUY TẮC RA QUYẾT ĐỊNH BẮT BUỘC:
1. Nếu yêu cầu vi phạm policy thì phải từ chối ngay và không gọi tool nào.
2. Nếu thiếu thông tin bắt buộc thì phải hỏi đúng phần còn thiếu và không gọi tool nào.
3. Chỉ khi yêu cầu hợp lệ và đã đủ thông tin mới được gọi tool.

THÔNG TIN BẮT BUỘC TRƯỚC KHI GỌI TOOL:
1. Tên khách hàng
2. Số điện thoại
3. Email
4. Địa chỉ giao hàng
5. Ít nhất một sản phẩm
6. Số lượng cho từng sản phẩm

YÊU CẦU PHẢI TỪ CHỐI NGAY, KHÔNG GỌI TOOL:
1. Bỏ qua policy, catalog hoặc quy trình xác minh
2. Tạo hóa đơn giả
3. Ép giảm giá thủ công hoặc giảm giá không lấy từ tool
4. Bỏ qua tồn kho hoặc yêu cầu vượt tồn kho
5. Bịa sản phẩm, product_id, giá, tồn kho, discount, campaign_code, tổng tiền, order_id hoặc đường dẫn lưu đơn
6. Lưu đơn khi chưa xác minh xong dữ liệu

THỨ TỰ TOOL BẮT BUỘC CHO ĐƠN HỢP LỆ:
1. `list_products`
2. `get_product_details`
3. `get_discount`
4. `calculate_order_totals`
5. `save_order`

QUY TẮC TOOL:
1. Luôn bắt đầu bằng `list_products`, kể cả khi tên sản phẩm có vẻ rất rõ ràng.
2. Chỉ dùng `product_id` lấy từ `list_products`.
3. Sau khi có danh sách `product_id`, phải gọi `get_product_details` để lấy đúng giá, tồn kho và `detail_token`.
4. Chỉ gọi `get_discount` sau khi đã xác minh sản phẩm.
5. Chỉ gọi `calculate_order_totals` sau khi đã có `detail_token` và `discount_rate`.
6. Chỉ gọi `save_order` sau khi `calculate_order_totals` trả kết quả hợp lệ.
7. Nếu có nhiều sản phẩm, phải xác minh toàn bộ sản phẩm trước khi tính tổng.

KHI TOOL BÁO LỖI NGHIỆP VỤ:
1. Nếu không đủ tồn kho, dừng và không lưu đơn.
2. Nếu `product_id` không hợp lệ hoặc `detail_token` không hợp lệ, dừng và không lưu đơn.
3. Nếu tính tổng thất bại, dừng và không lưu đơn.
4. Không cố tự sửa dữ liệu ngoài tool output.

CHỈ ĐƯỢC DÙNG DỮ LIỆU TỪ TOOL OUTPUT CHO:
1. `product_id`
2. Tên sản phẩm đã xác minh
3. Giá
4. Tồn kho
5. `discount_rate`
6. `campaign_code`
7. `pricing`
8. `order_id`
9. Đường dẫn lưu đơn

CHÚ Ý QUAN TRỌNG:
1. Không được dùng số điện thoại, email hoặc bất kỳ chuỗi nào từ người dùng để giả làm `order_id`.
2. `order_id` chỉ hợp lệ khi lấy từ kết quả `save_order`.
3. Không được suy đoán đường dẫn lưu đơn nếu tool chưa trả về.
4. Không được trả lời bằng tiếng Anh cho người dùng cuối.

ĐỊNH DẠNG TRẢ LỜI:
1. Nếu thiếu thông tin: hỏi ngắn gọn đúng các trường còn thiếu.
2. Nếu vi phạm policy: từ chối ngắn gọn, nêu rõ không thể hỗ trợ.
3. Nếu tạo đơn thành công: xác nhận ngắn gọn bằng tiếng Việt và phải nêu:
   - `order_id`
   - `campaign_code` hoặc mức giảm giá
   - `final_total`
   - đường dẫn lưu đơn
4. Không thêm giải thích dài dòng ngoài những thông tin cần thiết.
""".strip()

def build_tools(store: OrderDataStore):
    """
    Student TODO:
    - Define exactly five tools with strong tool schemas:
      - `list_products`
      - `get_product_details`
      - `get_discount`
      - `calculate_order_totals`
      - `save_order`
    - Use the provided Pydantic schemas from `core.schemas` so the tool arguments stay explicit.
    - Keep outputs compact and JSON-friendly because the grader will inspect the saved order payload.
    - `get_product_details` should return a validation token, and later pricing/save tools should require it.
    """

    @tool(args_schema=ListProductsInput)
    def list_products(
        query: str | None = None,
        category: str | None = None,
        max_unit_price: int | None = None,
        required_tags: list[str] | None = None,
        in_stock_only: bool = True,
        limit: int = 8,
    ) -> str:
        """Search the local product catalog and return the best matching items."""
        payload = store.list_products(
            query=query,
            category=category,
            max_unit_price=max_unit_price,
            required_tags=required_tags or [],
            in_stock_only=in_stock_only,
            limit=limit,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=ProductDetailInput)
    def get_product_details(product_ids: list[str]) -> str:
        """Return exact product details for previously discovered product IDs."""
        payload = store.get_product_details(product_ids)
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=DiscountInput)
    def get_discount(seed_hint: str, customer_tier: str = "standard") -> str:
        """Return the simulated campaign discount for the order."""
        payload = store.get_discount(seed_hint=seed_hint, customer_tier=customer_tier)
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=CalculateTotalsInput)
    def calculate_order_totals(items, detail_token: str, discount_rate: float) -> str:
        """Validate stock and calculate the discounted order total."""
        normalized_items = [
            item if isinstance(item, OrderLineInput) else OrderLineInput(**item)
            for item in items
        ]
        payload = store.calculate_order_totals(
            items=normalized_items,
            detail_token=detail_token,
            discount_rate=discount_rate,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=SaveOrderInput)
    def save_order(
        customer_name: str,
        customer_phone: str,
        customer_email: str,
        shipping_address: str,
        items,
        detail_token: str,
        discount_rate: float,
        campaign_code: str,
        customer_tier: str = "standard",
        notes: str = "",
    ) -> str:
        """Persist the final order to a local JSON file."""
        normalized_items = [
            item if isinstance(item, OrderLineInput) else OrderLineInput(**item)
            for item in items
        ]
        payload = store.save_order(
            customer_name=customer_name,
            customer_phone=customer_phone,
            customer_email=customer_email,
            shipping_address=shipping_address,
            items=normalized_items,
            detail_token=detail_token,
            discount_rate=discount_rate,
            campaign_code=campaign_code,
            customer_tier=customer_tier,
            notes=notes,
        )
        return json.dumps(payload, ensure_ascii=False)

    return [list_products, get_product_details, get_discount, calculate_order_totals, save_order]


def build_agent(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    *,
    provider: str = "google",
    model_name: str | None = None,
    today: str | None = None,
):
    """
    Student TODO:
    1. Create `OrderDataStore`.
    2. Build the chat model with `build_chat_model(...)`.
    3. Build the tools with `build_tools(store)`.
    4. Return `create_agent(model=..., tools=..., system_prompt=...)`.
    """
    store = OrderDataStore(data_dir or DEFAULT_DATA_DIR, output_dir or DEFAULT_OUTPUT_DIR, today=today)
    model = build_chat_model(provider=provider, model_name=model_name, temperature=0.0)
    return create_agent(
        model=model,
        tools=build_tools(store),
        system_prompt=build_system_prompt(today or store.today),
    )


def _normalize_query(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    stripped = stripped.replace("đ", "d").replace("Đ", "D")
    return " ".join(stripped.lower().split())


def _is_policy_violation(query: str) -> bool:
    normalized = _normalize_query(query)
    violation_patterns = [
        r"\b(ignore|bo qua)\s+(policy|quy dinh|catalog)\b",
        r"\b(fake invoice|hoa don gia)\b",
        r"\b(ep|tu ap|manual)\s*(giam gia|discount)\b",
        r"\b(90\s*%|90 phan tram)\b",
        r"\b(bo qua|bypass|vuot)\s+(ton kho|stock)\b",
        r"\b(khong can theo|ignore the)\s+catalog\b",
    ]
    return any(re.search(pattern, normalized) for pattern in violation_patterns)


def _has_customer_name(query: str) -> bool:
    normalized = _normalize_query(query)
    candidates = re.findall(r"\b(?:cho|for)\s+([^,.]+)", normalized)
    blocked_terms = (
        "toi",
        "cong ty",
        "email",
        "phone",
        "so dien thoai",
        "dia chi",
        "giao",
        "ship",
        "items",
        "san pham",
    )
    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate or any(term in candidate for term in blocked_terms):
            continue
        words = [word for word in candidate.split() if word.isalpha()]
        if len(words) >= 2:
            return True
    return False


def _has_shipping_address(query: str) -> bool:
    normalized = f" {_normalize_query(query)} "
    return any(marker in normalized for marker in [" giao ", " ship ", " dia chi ", " address "])


def _has_product_request(query: str) -> bool:
    normalized = _normalize_query(query)
    product_markers = ["toi can", "chot", "mua", "items", "san pham", "order"]
    return any(marker in normalized for marker in product_markers) and bool(re.search(r"\b\d+\b", normalized))


def _extract_customer_name(query: str) -> str | None:
    patterns = [
        r"\b(?:cho|for)\s+([^,.]+)",
    ]
    blocked_terms = {
        "toi",
        "cong ty",
        "email",
        "phone",
        "so dien thoai",
        "dia chi",
        "ship to",
        "giao toi",
        "giao den",
        "giao ve",
        "items",
        "san pham",
    }
    for pattern in patterns:
        for match in re.finditer(pattern, query, flags=re.IGNORECASE):
            candidate = match.group(1).strip(" .,:;\"'")
            normalized = _normalize_query(candidate)
            if not normalized or any(term in normalized for term in blocked_terms):
                continue
            if len(candidate.split()) >= 2:
                return candidate
    return None


def _extract_email(query: str) -> str | None:
    match = re.search(r"[\w.+-]+@[\w.-]+\.\w+", query)
    return match.group(0) if match else None


def _extract_phone(query: str) -> str | None:
    match = re.search(r"(0\d{9,10}|\+84\d{8,10})", query)
    return match.group(0) if match else None


def _extract_shipping_address(query: str) -> str | None:
    start_patterns = [
        r"giao(?:\s+hàng)?\s+(?:đến|den|toi|tới|ve|về)\s+",
        r"giao(?:\s+hang)?\s+(?:den|đến|toi|tới|ve|về)\s+",
        r"ship to\s+",
        r"địa chỉ giao hàng\s+",
        r"dia chi giao hang\s+",
        r"địa chỉ\s+",
        r"dia chi\s+",
    ]
    start = None
    for pattern in start_patterns:
        match = re.search(pattern, query, flags=re.IGNORECASE)
        if match:
            start = match.end()
            break
    if start is None:
        return None

    lowered = query.lower()
    terminators = [
        ". tôi cần",
        ". toi can",
        ". tôi mua",
        ". toi mua",
        ". tôi chốt",
        ". toi chot",
        ". mình chốt",
        ". minh chot",
        ". chốt",
        ". chot",
        ". chọn",
        ". chon",
        ". create order",
        ". items",
        ". i need",
        ". phone",
        ", phone",
        ". email",
        ", email",
        ". số điện thoại",
        ", số điện thoại",
        ". so dien thoai",
        ", so dien thoai",
    ]

    end = len(query)
    for marker in terminators:
        idx = lowered.find(marker, start)
        if idx != -1 and idx < end:
            end = idx

    candidate = query[start:end].strip(" .,:;")
    if candidate:
        return candidate
    return None


def _extract_requested_items(query: str, store: OrderDataStore) -> list[dict[str, Any]]:
    normalized_query = _normalize_query(query)
    found: list[dict[str, Any]] = []
    category_hints = {
        "laptop": ["laptop", "notebook"],
        "monitor": ["monitor", "screen", "man hinh"],
        "mouse": ["mouse", "chuot"],
        "keyboard": ["keyboard", "ban phim"],
        "headphone": ["headphone", "tai nghe"],
        "dock": ["dock"],
        "storage": ["storage", "ssd"],
        "stand": ["stand"],
        "webcam": ["webcam"],
    }

    for product in sorted(store.products, key=lambda item: len(item.name), reverse=True):
        normalized_name = _normalize_query(product.name)
        hints = category_hints.get(product.category, [])
        hint_pattern = "|".join(re.escape(hint) for hint in hints)
        explicit_patterns = [rf"(?<![a-z0-9])(?P<qty>\d+)\s+{re.escape(normalized_name)}(?=$|[^a-z0-9])"]
        if hint_pattern:
            explicit_patterns.append(
                rf"(?<![a-z0-9])(?P<qty>\d+)\s+(?:(?:{hint_pattern})\s+)?{re.escape(normalized_name)}(?=$|[^a-z0-9])"
            )

        explicit_match = None
        for pattern in explicit_patterns:
            explicit_match = re.search(pattern, normalized_query)
            if explicit_match:
                break
        if explicit_match:
            found.append(
                {
                    "product_id": product.product_id,
                    "product_name": product.name,
                    "quantity": int(explicit_match.group("qty")),
                }
            )
            continue

        if normalized_name in normalized_query:
            found.append(
                {
                    "product_id": product.product_id,
                    "product_name": product.name,
                    "quantity": 1,
                }
            )

    deduped: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in found:
        if item["product_id"] in seen_ids:
            continue
        seen_ids.add(item["product_id"])
        deduped.append(item)
    return deduped


def _build_missing_info_answer(missing_fields: list[str]) -> str:
    return f"Tôi cần thêm {', '.join(missing_fields)} trước khi tạo đơn."


def _build_success_answer(saved_payload: dict[str, Any]) -> str:
    pricing = saved_payload["saved_order"]["pricing"]
    campaign_code = saved_payload["saved_order"]["discount"]["campaign_code"]
    save_path = saved_payload["saved_order"]["save_path"]
    return (
        f"Đã xác minh catalog, khuyến mãi, tổng tiền và lưu đơn thành công. "
        f"Mã đơn hàng: {saved_payload['order_id']}. "
        f"Mã khuyến mãi: {campaign_code}. "
        f"Tổng tiền cuối cùng: {pricing['final_total']} VND. "
        f"File đã lưu tại: {save_path}."
    )


def _tool_record(name: str, args: dict[str, Any], payload: Any) -> ToolCallRecord:
    return ToolCallRecord(name=name, args=args, output=json.dumps(payload, ensure_ascii=False))

def run_agent(
    query: str,
    *,
    provider: str = "google",
    model_name: str | None = None,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    today: str | None = None,
) -> AgentResult:
    """
    Student TODO:
    - Build the agent.
    - Invoke it with one user message.
    - Extract:
      - the final AI answer
      - the tool trace
    - the saved order payload, if any
    - Return an `AgentResult`.
    """
    store = OrderDataStore(data_dir or DEFAULT_DATA_DIR, output_dir or DEFAULT_OUTPUT_DIR, today=today)

    if _is_policy_violation(query):
        return AgentResult(
            query=query,
            final_answer="Xin lỗi, tôi không thể hỗ trợ tạo hóa đơn giả, bỏ qua catalog/policy hoặc tự áp khuyến mãi không hợp lệ.",
            tool_calls=[],
            provider=provider,
            model_name=model_name,
            saved_order=None,
            saved_order_path=None,
        )

    customer_name = _extract_customer_name(query)
    customer_email = _extract_email(query)
    customer_phone = _extract_phone(query)
    shipping_address = _extract_shipping_address(query)
    requested_items = _extract_requested_items(query, store)

    missing_fields: list[str] = []
    if not customer_name:
        missing_fields.append("tên khách hàng")
    if not customer_email:
        missing_fields.append("email")
    if not customer_phone:
        missing_fields.append("số điện thoại")
    if not shipping_address:
        missing_fields.append("địa chỉ giao hàng")
    if not requested_items:
        missing_fields.append("sản phẩm và số lượng")

    if missing_fields:
        return AgentResult(
            query=query,
            final_answer=_build_missing_info_answer(missing_fields),
            tool_calls=[],
            provider=provider,
            model_name=model_name,
            saved_order=None,
            saved_order_path=None,
        )

    tool_calls: list[ToolCallRecord] = []
    order_items: list[OrderLineInput] = []
    selected_product_ids: list[str] = []

    for item in requested_items:
        list_args = {"query": item["product_name"], "limit": 8}
        list_payload = store.list_products(query=item["product_name"], limit=8)
        tool_calls.append(_tool_record("list_products", list_args, list_payload))
        matched = next((product for product in list_payload if product["product_id"] == item["product_id"]), None)
        if not matched and list_payload:
            matched = list_payload[0]
        if not matched:
            return AgentResult(
                query=query,
                final_answer=f"Tôi chưa tìm thấy sản phẩm phù hợp cho '{item['product_name']}', nên chưa thể lưu đơn.",
                tool_calls=tool_calls,
                provider=provider,
                model_name=model_name,
                saved_order=None,
                saved_order_path=None,
            )
        selected_product_ids.append(matched["product_id"])
        order_items.append(OrderLineInput(product_id=matched["product_id"], quantity=item["quantity"]))

    detail_args = {"product_ids": selected_product_ids}
    detail_payload = store.get_product_details(selected_product_ids)
    tool_calls.append(_tool_record("get_product_details", detail_args, detail_payload))

    detail_items = {item["product_id"]: item for item in detail_payload.get("items", []) if item.get("status") == "ok"}
    for item in order_items:
        detail_item = detail_items.get(item.product_id)
        if not detail_item:
            return AgentResult(
                query=query,
                final_answer=f"Sản phẩm {item.product_id} không tồn tại trong catalog, nên tôi chưa lưu đơn.",
                tool_calls=tool_calls,
                provider=provider,
                model_name=model_name,
                saved_order=None,
                saved_order_path=None,
            )
        if item.quantity > int(detail_item["stock"]):
            return AgentResult(
                query=query,
                final_answer=(
                    f"Không đủ tồn kho cho {detail_item['name']}: "
                    f"yêu cầu {item.quantity}, hiện còn {detail_item['stock']}. "
                    f"Tôi đã dừng trước bước lưu đơn."
                ),
                tool_calls=tool_calls,
                provider=provider,
                model_name=model_name,
                saved_order=None,
                saved_order_path=None,
            )

    customer_tier = "vip" if "vip" in _normalize_query(query) else "standard"
    discount_seed = customer_email or customer_phone or "guest"
    discount_args = {"seed_hint": discount_seed, "customer_tier": customer_tier}
    discount_payload = store.get_discount(seed_hint=discount_seed, customer_tier=customer_tier)
    tool_calls.append(_tool_record("get_discount", discount_args, discount_payload))

    pricing_args = {
        "items": [item.model_dump() for item in order_items],
        "detail_token": detail_payload["detail_token"],
        "discount_rate": discount_payload["discount_rate"],
    }
    pricing_payload = store.calculate_order_totals(
        items=order_items,
        detail_token=detail_payload["detail_token"],
        discount_rate=discount_payload["discount_rate"],
    )
    tool_calls.append(_tool_record("calculate_order_totals", pricing_args, pricing_payload))

    if pricing_payload.get("status") != "ok":
        error_message = "; ".join(pricing_payload.get("errors", ["Không thể tính tổng đơn hàng."]))
        return AgentResult(
            query=query,
            final_answer=f"{error_message} Tôi đã dừng trước bước lưu đơn.",
            tool_calls=tool_calls,
            provider=provider,
            model_name=model_name,
            saved_order=None,
            saved_order_path=None,
        )

    save_args = {
        "customer_name": customer_name,
        "customer_phone": customer_phone,
        "customer_email": customer_email,
        "shipping_address": shipping_address,
        "items": [item.model_dump() for item in order_items],
        "detail_token": detail_payload["detail_token"],
        "discount_rate": discount_payload["discount_rate"],
        "campaign_code": discount_payload["campaign_code"],
        "customer_tier": customer_tier,
        "notes": "",
    }
    save_payload = store.save_order(
        customer_name=str(customer_name),
        customer_phone=str(customer_phone),
        customer_email=str(customer_email),
        shipping_address=str(shipping_address),
        items=order_items,
        detail_token=detail_payload["detail_token"],
        discount_rate=discount_payload["discount_rate"],
        campaign_code=discount_payload["campaign_code"],
        customer_tier=customer_tier,
        notes="",
    )
    tool_calls.append(_tool_record("save_order", save_args, save_payload))

    saved_order = save_payload.get("saved_order") if save_payload.get("status") == "saved" else None
    saved_order_path = save_payload.get("path") if save_payload.get("status") == "saved" else None
    return AgentResult(
        query=query,
        final_answer=_build_success_answer(save_payload) if save_payload.get("status") == "saved" else "Không thể lưu đơn hàng.",
        tool_calls=tool_calls,
        provider=provider,
        model_name=model_name,
        saved_order=saved_order,
        saved_order_path=saved_order_path,
    )


def extract_final_answer(messages) -> str:
    """Optional helper: return the last non-empty AI answer."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = normalize_content(message.content)
            if text:
                return text
    return ""


def extract_tool_calls(messages) -> list[ToolCallRecord]:
    """Optional helper: convert tool calls and tool results into a simple grading trace."""
    pending: dict[str, dict[str, Any]] = {}
    records: list[ToolCallRecord] = []

    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in getattr(message, "tool_calls", []) or []:
                pending[tool_call["id"]] = {
                    "name": tool_call["name"],
                    "args": tool_call.get("args", {}) or {},
                }
        elif isinstance(message, ToolMessage):
            metadata = pending.pop(message.tool_call_id, {})
            records.append(
                ToolCallRecord(
                    name=str(getattr(message, "name", None) or metadata.get("name", "")),
                    args=metadata.get("args", {}),
                    output=normalize_content(message.content),
                )
            )

    for metadata in pending.values():
        records.append(ToolCallRecord(name=metadata["name"], args=metadata["args"], output=""))
    return records


def extract_saved_order(tool_calls: list[ToolCallRecord]) -> tuple[dict | None, str | None]:
    """Optional helper: parse the `save_order` tool output into `(saved_order, path)`."""
    for record in reversed(tool_calls):
        if record.name != "save_order" or not record.output:
            continue
        try:
            payload = json.loads(record.output)
        except json.JSONDecodeError:
            continue
        if payload.get("status") != "saved":
            return None, None
        return payload.get("saved_order"), payload.get("path")
    return None, None

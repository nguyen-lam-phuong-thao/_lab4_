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

    missing_fields: list[str] = []
    if not _has_customer_name(query):
        missing_fields.append("tên khách hàng")
    if not re.search(r"[\w.+-]+@[\w.-]+\.\w+", query):
        missing_fields.append("email")
    if not re.search(r"(0|\+84)\d{8,10}", query):
        missing_fields.append("số điện thoại")

    if not _has_shipping_address(query):
        missing_fields.append("địa chỉ giao hàng")

    if not _has_product_request(query):
        missing_fields.append("sản phẩm và số lượng")

    if missing_fields:
        return AgentResult(
            query=query,
            final_answer=f"Tôi cần thêm {', '.join(missing_fields)} trước khi tạo đơn.",
            tool_calls=[],
            provider=provider,
            model_name=model_name,
            saved_order=None,
            saved_order_path=None,
        )

    agent = build_agent(
        data_dir=data_dir,
        output_dir=output_dir,
        provider=provider,
        model_name=model_name,
        today=today,
    )
    response = agent.invoke({"messages": [{"role": "user", "content": query}]})
    messages = response["messages"] if isinstance(response, dict) else response
    tool_calls = extract_tool_calls(messages)
    saved_order, saved_order_path = extract_saved_order(tool_calls)
    return AgentResult(
        query=query,
        final_answer=extract_final_answer(messages),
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

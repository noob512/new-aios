# 导入 Pydantic 的 BaseModel，用于创建数据模型
from pydantic import BaseModel
# 导入 Python 标准库和 typing 模块中的类型提示工具
from typing import Any, TypeAlias, Callable, List, Dict
# 导入 Python 标准库中的线程安全队列
from queue import Queue

# --- 类型别名定义 ---

# 定义 LLMRequestQueue 的类型别名，表示一个队列，用于存储 LLM 请求
# 使用 Python 标准库的 Queue 类，它提供了线程安全的操作
LLMRequestQueue: TypeAlias = Queue
# LLMRequestQueue: TypeAlias = []  # 这行被注释掉，表示队列不是简单的 Python 列表

# 定义 LLMRequestQueueGetMessage 的类型别名
# 它是一个可调用对象（函数），不接受参数，返回值为 None
# 代表从队列中获取消息的操作
LLMRequestQueueGetMessage: TypeAlias = Callable[[], None]

# 定义 LLMRequestQueueAddMessage 的类型别名
# 它是一个可调用对象（函数），接受一个字符串参数，返回值为 None
# 代表向队列中添加消息的操作
LLMRequestQueueAddMessage: TypeAlias = Callable[[str], None]

# 定义 LLMRequestQueueCheckEmpty 的类型别名
# 它是一个可调用对象（函数），不接受参数，返回一个布尔值
# 代表检查队列是否为空的操作
LLMRequestQueueCheckEmpty: TypeAlias = Callable[[], bool]


class LLMParams(BaseModel):

    # 必需字段：一个包含 LLM 配置信息的字典列表

    llm_configs: List[Dict[str, Any]]

    # 可选字段：日志模式，默认值为 ("console",) <- 这里有问题，应该是个字符串

    log_mode: str = "console"  # 修正：设置默认值为字符串 "console"

    # 可选字段：是否使用上下文管理器，默认值为 False

    use_context_manager: bool = False


# --- 关于 Pydantic BaseModel 的解释 ---

"""
**Pydantic BaseModel 是什么？**

Pydantic 是一个用于数据解析和验证的 Python 库，其核心是 BaseModel 类。

1.  **数据模型定义**：BaseModel 允许你像定义 Python 类一样定义数据结构（模型）。
    类中的每个属性（attribute）都代表数据模型中的一个字段。

2.  **类型提示**：它利用 Python 的类型提示（typing 模块）来定义字段的类型（如 str, int, List, Dict, 自定义类等）。
    这使得代码更清晰，并能提供运行时的类型检查。

3.  **自动验证**：当你创建一个继承自 BaseModel 的类的实例时（例如 `my_params = LLMParams(**some_data)`），
    Pydantic 会自动验证传入的数据是否符合模型中定义的类型和约束。
    如果数据不符合（例如，期望一个整数但传入了字符串），它会抛出 ValidationError。

4.  **数据解析**：它能将原始数据（如字典、JSON）自动解析并转换为 Python 对象（模型实例），
    同时进行验证。

5.  **默认值**：你可以为模型字段设置默认值。

6.  **数据导出**：模型实例可以轻松地转换回字典（`.model_dump()`）或 JSON 字符串（`.model_dump_json()`）。

在 `useCore` 函数的例子中，`@validate(LLMParams)` 装饰器（虽然不是 Pydantic 自带的标准装饰器，但功能类似）或手动验证逻辑
会确保传入的 `params` 必须是一个符合 `LLMParams` 模型定义的有效对象，从而保证了函数输入的正确性和健壮性。
"""
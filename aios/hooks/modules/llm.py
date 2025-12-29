from random import randint

from typing import Tuple

# from aios.llm_core.llms import LLM
from aios.llm_core.adapter import LLMAdapter as LLM

from aios.hooks.types.llm import (
    LLMParams,
    LLMRequestQueue,
    LLMRequestQueueAddMessage,
    LLMRequestQueueGetMessage,
    LLMRequestQueueCheckEmpty
)
from aios.hooks.utils.validate import validate
from aios.hooks.stores import queue as QueueStore, processes as ProcessStore

ids = []  # List to store process IDs

@validate(LLMParams)  # 装饰器：在函数执行前自动验证传入参数 `params` 是否符合 `LLMParams` Pydantic 模型的定义
def useCore(params: LLMParams) -> LLM:
    """
    初始化并返回一个大语言模型 (LLM) 实例。

    Args:
        params (LLMParams): 包含 LLM 初始化所需参数的 Pydantic 模型实例。

    Returns:
        LLM: 初始化好的 LLM 类实例。
    """
    # 1. 调用 LLM 类的构造函数
    # 2. 使用 `**params.model_dump()` 将 Pydantic 模型 `params` 中的所有字段和值解包为关键字参数
    #    例如，如果 params 包含 {'model': 'gpt-4', 'temperature': 0.7}，
    #    则等同于调用 LLM(model='gpt-4', temperature=0.7)
    #将一个 Pydantic 模型实例（在这里是 params）转换成一个标准的 Python 字典
    # 3. 返回创建的 LLM 实例
    return LLM(**params.model_dump())


def useLLMRequestQueue() -> (
    Tuple[LLMRequestQueue, LLMRequestQueueGetMessage, LLMRequestQueueAddMessage, LLMRequestQueueCheckEmpty]
):
    """
    创建并返回一个用于 LLM 请求的队列以及管理该队列的辅助方法。

    该函数负责初始化一个 LLMRequestQueue 实例，并将其注册到全局的 QueueStore 中。
    同时，它还定义并返回了三个与该队列实例绑定的闭包函数，用于后续安全地进行
    消息的获取、添加和队列状态检查操作，避免了直接暴露 QueueStore 的细节。

    返回:
        Tuple: 一个包含以下元素的元组:
            - LLMRequestQueue: 创建的 LLM 请求队列实例。
            - LLMRequestQueueGetMessage: 用于从此队列获取消息的函数。
            - LLMRequestQueueAddMessage: 用于向此队列添加消息的函数。
            - LLMRequestQueueCheckEmpty: 用于检查此队列是否为空的函数。
    """
    # r_str = (
    #     generate_random_string()
    # )  # Generate a random string for queue identification
    # 使用固定的字符串 "llm" 作为队列的标识符 (key)
    r_str = "llm"
    # 创建一个 LLMRequestQueue 实例
    _ = LLMRequestQueue()

    # 将创建的 LLM 请求队列实例存储到 QueueStore 的 REQUEST_QUEUE 字典中
    # 以便后续可以通过标识符 "llm" 访问该队列
    QueueStore.REQUEST_QUEUE[r_str] = _

    # 定义一个内部函数 getMessage
    # 该函数用于从队列 _ 中获取消息
    def getMessage():
        # 调用 QueueStore 的 getMessage 方法来获取队列 _ 中的消息
        return QueueStore.getMessage(_)

    # 定义一个内部函数 addMessage
    # 该函数用于向队列 _ 中添加消息
    def addMessage(message: str): # message 参数是要添加到队列的字符串
        # 调用 QueueStore 的 addMessage 方法将消息添加到队列 _
        return QueueStore.addMessage(_, message)

    # 定义一个内部函数 isEmpty
    # 该函数用于检查队列 _ 是否为空
    def isEmpty():
        # 调用 QueueStore 的 isEmpty 方法来检查队列 _ 是否为空
        return QueueStore.isEmpty(_)

    # 返回一个元组，包含队列实例、获取消息函数、添加消息函数和检查空队列函数
    return _, getMessage, addMessage, isEmpty

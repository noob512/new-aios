from .base import BaseMemoryManager


class MemoryManager:
    """
    AIOS 系统的内存管理器。
    
    该类作为内存管理系统的高级接口，
    将操作委托给 BaseMemoryManager 实现。它提供了
    用于代理与内存子系统交互的简化 API。
    
    属性:
        memory_manager (BaseMemoryManager): 底层内存管理实现
    """
    def __init__(
        self,
        log_mode: str = "console",
    ):
        """
        初始化 MemoryManager。
        
        参数:
            log_mode (str, optional): 内存操作的日志模式。默认为 "console"。
        """
        self.memory_manager = BaseMemoryManager(
            log_mode=log_mode
        )
        
    def address_request(
        self,
        agent_request,
    ) -> None:
        """
        处理智能体的内存请求。

        该方法将内存操作委托给底层的 BaseMemoryManager 实例来执行。
        它充当一个代理或转发器，将请求传递给实际的内存管理实现。

        参数:
            agent_request: 来自智能体的内存请求对象，包含了操作类型、数据等信息。

        返回:
            内存操作的结果（具体返回值根据操作类型而变化）。
        """
        # 调用 self.memory_manager 实例的 address_request 方法来处理具体的内存请求
        # 该方法的具体返回值取决于 memory_manager 的实现和 agent_request 的内容
        return self.memory_manager.address_request(agent_request)

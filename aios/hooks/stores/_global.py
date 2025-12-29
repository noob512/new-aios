# global variables

# 从 aios.hooks.modules.llm 模块导入 useLLMRequestQueue 函数
# 该函数用于创建和管理 LLM (大语言模型) 请求队列
from aios.hooks.modules.llm import useLLMRequestQueue

# 从 aios.hooks.modules.memory 模块导入 useMemoryRequestQueue 函数
# 该函数用于创建和管理 Memory (内存) 请求队列
from aios.hooks.modules.memory import useMemoryRequestQueue

# 从 aios.hooks.modules.storage 模块导入 useStorageRequestQueue 函数
# 该函数用于创建和管理 Storage (存储) 请求队列
from aios.hooks.modules.storage import useStorageRequestQueue

# 从 aios.hooks.modules.tool 模块导入 useToolRequestQueue 函数
# 该函数用于创建和管理 Tool (工具) 请求队列
from aios.hooks.modules.tool import useToolRequestQueue

# 调用 useLLMRequestQueue() 函数，解包返回的元组
# 创建全局 LLM 请求队列实例及其操作函数
(
    global_llm_req_queue,                 # 全局 LLM 请求队列实例
    global_llm_req_queue_get_message,     # 从 LLM 队列获取消息的函数
    global_llm_req_queue_add_message,     # 向 LLM 队列添加消息的函数
    global_llm_req_queue_is_empty,        # 检查 LLM 队列是否为空的函数
) = useLLMRequestQueue()

# 调用 useMemoryRequestQueue() 函数，解包返回的元组
# 创建全局 Memory 请求队列实例及其操作函数
(
    global_memory_req_queue,              # 全局 Memory 请求队列实例
    global_memory_req_queue_get_message,  # 从 Memory 队列获取消息的函数
    global_memory_req_queue_add_message,  # 向 Memory 队列添加消息的函数
    global_memory_req_queue_is_empty,     # 检查 Memory 队列是否为空的函数
) = useMemoryRequestQueue()

# 调用 useStorageRequestQueue() 函数，解包返回的元组
# 创建全局 Storage 请求队列实例及其操作函数
(
    global_storage_req_queue,             # 全局 Storage 请求队列实例
    global_storage_req_queue_get_message, # 从 Storage 队列获取消息的函数
    global_storage_req_queue_add_message, # 向 Storage 队列添加消息的函数
    global_storage_req_queue_is_empty,    # 检查 Storage 队列是否为空的函数
) = useStorageRequestQueue()

# 调用 useToolRequestQueue() 函数，解包返回的元组
# 创建全局 Tool 请求队列实例及其操作函数
(
    global_tool_req_queue,                # 全局 Tool 请求队列实例
    global_tool_req_queue_get_message,    # 从 Tool 队列获取消息的函数
    global_tool_req_queue_add_message,    # 向 Tool 队列添加消息的函数
    global_tool_req_queue_is_empty        # 检查 Tool 队列是否为空的函数
) = useToolRequestQueue()
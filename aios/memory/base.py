# This file provides a wrapper on memory access, similarly to working with
# pointers in low level languages
# The memory is organized in blocks of a single byte
from cerebrum.memory.apis import MemoryQuery, MemoryResponse
# Remove the circular import
# from aios.syscall.memory import MemorySyscall
from .retrievers import ChromaRetriever, QdrantRetriever
from aios.config.config_manager import config as global_config
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .note import MemoryNote
import os

# use C compatible data types for maximum memory efficiency

# abstract implementation of memory utilities for thread safe access
class BaseMemoryManager:
    """
    用于线程安全访问的内存管理实用程序的基础实现。

    该类为 AIOS 系统中的内存操作提供了核心功能，
    包括添加、删除、更新和检索内存。它充当
    内存访问的包装器，类似于在低级语言中使用指针。

    内存系统使用 ChromaDB/Qdrant 作为向量数据库，以便根据内容相似性
    高效地进行内存笔记的语义检索。

    属性:
        qdrant_retriever (ChromaRetriever | QdrantRetriever): 用于存储和
                                           检索内存的向量数据库检索器
        memories (Dict): 将内存 ID 映射到内存对象的字典
    """
    def __init__(self, log_mode):
        """
        初始化 BaseMemoryManager。

        参数:
            log_mode (str): 内存操作的日志模式
        """
        # 从全局配置中获取存储配置，如果未配置则返回空字典
        storage_cfg = global_config.get_storage_config() or {}
        # 确定要使用的向量数据库后端，优先级为：存储配置 -> 环境变量 -> 默认值 "chroma"
        backend = (storage_cfg.get("vector_db_backend") or os.environ.get("VECTOR_DB_BACKEND") or "chroma").lower()
        # 根据确定的后端类型，实例化对应的检索器 (QdrantRetriever 或 ChromaRetriever)
        if backend == "qdrant":
            self.retriever = QdrantRetriever()
        else:
            self.retriever = ChromaRetriever()
        # 初始化一个字典，用于在内存中存储所有内存对象，键为内存 ID，值为内存对象
        self.memories = {}

    def _analyze_query_to_memory(self, query: MemoryQuery) -> 'MemoryNote':
        """
        Convert a MemoryQuery to a MemoryNote object.

        Args:
            query (MemoryQuery): Memory query containing parameters

        Returns:
            MemoryNote: Memory note created from query parameters
        """
        from .note import MemoryNote  # Import here to avoid circular dependency
        params = query.params
        valid_keys = ["content", "id", "keywords", "links", "retrieval_count",
             "timestamp", "last_accessed", "context", "evolution_history",
             "category", "tags"]

        # Extract metadata if present
        metadata = params.get("metadata", {})

        # Create a copy of params to avoid modifying the original
        filtered_data = {}

        # Add direct parameters
        for k in params:
            if k in valid_keys:
                filtered_data[k] = params[k]

        # Handle memory_id specifically
        if "memory_id" in params and "id" not in filtered_data:
            filtered_data["id"] = params["memory_id"]

        # Add metadata fields if they exist
        if "tags" in metadata and "tags" not in filtered_data:
            filtered_data["tags"] = metadata.get("tags", [])
        if "keywords" in metadata and "keywords" not in filtered_data:
            filtered_data["keywords"] = metadata.get("keywords", [])
        if "category" in metadata and "category" not in filtered_data:
            filtered_data["category"] = metadata.get("category", "Uncategorized")

        memory_note = MemoryNote(**filtered_data)
        return memory_note

    def address_request(self, memory_syscall):
        """
        将内存系统调用路由到相应的方法。

        该方法检查传入的系统调用对象的类型和操作类型，
        然后调用对应的内存管理方法（如 add_memory, remove_memory 等）。

        Args:
            memory_syscall: 包含操作类型和参数的内存系统调用对象

        Raises:
            TypeError: 如果 memory_syscall 不是 MemorySyscall 类型
            ValueError: 如果操作类型无效
        """
        # 为避免循环依赖，在方法内部导入 MemorySyscall 类
        from aios.syscall.memory import MemorySyscall
        # 检查传入的 memory_syscall 是否为 MemorySyscall 类的实例
        if not isinstance(memory_syscall, MemorySyscall):
            # 如果不是，则抛出 TypeError
            raise TypeError(f"Expected MemorySyscall, got {type(memory_syscall)}")

        # （注释掉的代码）：原本可能在这里分析查询以生成 memory_note
        # memory_note = self._analyze_query_to_memory(memory_syscall.query)

        # 根据系统调用对象中的操作类型字段进行路由
        if memory_syscall.query.operation_type == "add_memory":
            # 如果是添加内存操作，则先分析查询生成 memory_note，然后调用 add_memory 方法
            memory_note = self._analyze_query_to_memory(memory_syscall.query)
            return self.add_memory(memory_note)
        elif memory_syscall.query.operation_type == "remove_memory":
            # 如果是移除内存操作，则从参数中获取 memory_id 并调用 remove_memory 方法
            return self.remove_memory(memory_syscall.query.params["memory_id"])
        elif memory_syscall.query.operation_type == "update_memory":
            # 如果是更新内存操作，则先分析查询生成 memory_note，然后调用 update_memory 方法
            memory_note = self._analyze_query_to_memory(memory_syscall.query)
            return self.update_memory(memory_note)
        elif memory_syscall.query.operation_type == "get_memory":
            # 如果是获取内存操作，则从参数中获取 memory_id 并调用 get_memory 方法
            return self.get_memory(memory_syscall.query.params["memory_id"])
        elif memory_syscall.query.operation_type == "retrieve_memory":
            # 如果是检索内存操作，则直接将查询对象传递给 retrieve_memory 方法
            return self.retrieve_memory(memory_syscall.query)
        elif memory_syscall.query.operation_type == "retrieve_memory_raw":
            # 如果是原始检索内存操作，则直接将查询对象传递给 _retrieve_memory_raw 方法
            return self._retrieve_memory_raw(memory_syscall.query)
        else:
            # 如果操作类型不在上述列表中，则抛出 ValueError
            raise ValueError(f"Invalid operation: {memory_syscall.query.operation_type}")

    def add_memory(self, memory_note):
        """
        Add a memory note to the storage.

        Args:
            memory_note (MemoryNote): Memory note to add

        Returns:
            str: ID of the added memory

        Raises:
            TypeError: If memory_note is not a MemoryNote
        """
        from .note import MemoryNote  # Import here to avoid circular dependency
        if not isinstance(memory_note, MemoryNote):
            raise TypeError(f"Expected MemoryNote, got {type(memory_note)}")

        metadata = {
            "context": memory_note.context,
            "keywords": memory_note.keywords,
            "tags": memory_note.tags,
            "category": memory_note.category,
            "timestamp": memory_note.timestamp
        }
        self.retriever.add_document(document=memory_note.content, metadata=metadata, doc_id=memory_note.id)
        self.memories[memory_note.id] = memory_note
        return MemoryResponse(success=True, memory_id=memory_note.id)

    def remove_memory(self, memory_id):
        """
        Remove a memory note from storage.

        Args:
            memory_note (MemoryNote): Memory note to remove

        Returns:
            bool: True if memory was removed, False if it wasn't found

        Raises:
            TypeError: If memory_note is not a MemoryNote
        """
        # memory_id = memory_note.id
        if memory_id in self.memories:
            self.retriever.delete_document(memory_id)
            # Delete from local storage
            del self.memories[memory_id]
            return MemoryResponse(success=True, memory_id=memory_id)
        return MemoryResponse(success=False, error="Memory not found")

    def update_memory(self, memory_note):
        """
        Update an existing memory note.

        Args:
            memory_note (MemoryNote): Memory note with updated data

        Returns:
            MemoryResponse: Response with success status and memory ID

        Raises:
            TypeError: If memory_note is not a MemoryNote
        """
        from .note import MemoryNote  # Import here to avoid circular dependency
        if not isinstance(memory_note, MemoryNote):
            raise TypeError(f"Expected MemoryNote, got {type(memory_note)}")

        # Get memory_id from the memory_note
        memory_id = memory_note.id
        print("Updating memory with ID:", memory_id)
        print("Current memories:", list(self.memories.keys()))

        # Check if the memory exists
        if memory_id not in self.memories:
            print(f"Memory with ID {memory_id} not found in memory store")
            return MemoryResponse(success=False, error="Memory not found")

        # Get the existing memory to preserve any fields not provided in the update
        existing_memory = self.memories[memory_id]
        print(f"Found existing memory: {existing_memory.id}")

        # Update only the fields that are provided in the memory_note
        if memory_note.content is not None:
            existing_memory.content = memory_note.content
        if memory_note.keywords:
            existing_memory.keywords = memory_note.keywords
        if memory_note.tags:
            existing_memory.tags = memory_note.tags
        if memory_note.category:
            existing_memory.category = memory_note.category

        # Update timestamp
        existing_memory.timestamp = memory_note.timestamp or existing_memory.timestamp

        # Save the updated memory
        self.memories[memory_id] = existing_memory
        print(f"Updated memory in memory store: {memory_id}")

        metadata = {
            "context": existing_memory.context,
            "keywords": existing_memory.keywords,
            "tags": existing_memory.tags,
            "category": existing_memory.category,
            "timestamp": existing_memory.timestamp
        }
        self.retriever.delete_document(memory_id)
        self.retriever.add_document(document=existing_memory.content, metadata=metadata, doc_id=memory_id)
        print(f"Updated memory in vector DB: {memory_id}")

        return MemoryResponse(success=True, memory_id=memory_id)

    def get_memory(self, memory_id: str) -> 'MemoryNote':
        """
        Retrieve a memory note by ID.

        Args:
            memory_id (str): ID of the memory note to retrieve

        Returns:
            MemoryNote: Retrieved memory note, or None if not found

        Raises:
            TypeError: If memory_id is not a str
        """
        if not isinstance(memory_id, str):
            return MemoryResponse(success=False,error="Memory id must be a string")
        # print("memories: ", self.memories)
        if memory_id not in self.memories:
            return MemoryResponse(success=False,error="Memory not found")
        # print(self.memories[memory_id])
        return MemoryResponse(success=True, content=self.memories[memory_id].content, metadata={'keywords': self.memories[memory_id].keywords, 'tags': self.memories[memory_id].tags, 'category': self.memories[memory_id].category, 'timestamp': self.memories[memory_id].timestamp})

    def _retrieve_memory_raw(self, memory_query: MemoryQuery):
        """
        Retrieve memories similar to the query content.

        Args:
            memory_query (MemoryQuery): Query containing search content and parameters

        Returns:
            List[MemoryNote]: List of memory notes matching the query, limited by k
        """
        print("memory_query: ", memory_query)
        print("memory_query.params: ", memory_query.params)
        print(type(memory_query.params))
        content = memory_query.params["content"]
        print(type(content))
        if "k" not in memory_query.params:
            k = 5
        else:
            k = memory_query.params["k"]
        search_results = self.retriever.search(content, k)
        retrieved_memories = []

        if 'ids' in search_results and search_results['ids']:
            # Get the first list of IDs (corresponding to our single query)
            doc_ids = search_results['ids'][0] if isinstance(search_results['ids'][0], list) else search_results['ids']

            # Process each document ID
            for doc_id in doc_ids:
                memory = self.memories.get(doc_id)
                if memory:
                    retrieved_memories.append(memory)

        return retrieved_memories[:k]

    def retrieve_memory(self, memory_query: MemoryQuery):
        """
        Retrieve memories similar to the query content.

        Args:
            memory_query (MemoryQuery): Query containing search content and parameters

        Returns:
            List[MemoryNote]: List of memory notes matching the query, limited by k
        """
        content = memory_query.params["content"]
        k = memory_query.params["k"]
        retrieved_results = self.retriever.search(content, k)
        retrieved_memories = []

        # Process retrieved results
        print("retrieved_results", retrieved_results)

        # Since we only have one query, we need to access the first list of IDs
        if 'ids' in retrieved_results and retrieved_results['ids']:
            # Get the first list of IDs (corresponding to our single query)
            doc_ids = retrieved_results['ids'][0] if isinstance(retrieved_results['ids'][0], list) else retrieved_results['ids']

            # Process each document ID
            for doc_id in doc_ids:
                memory = self.memories.get(doc_id)
                if memory:
                    retrieved_memories.append(memory)

        retrieved_results = []
        for retrieve_memory in retrieved_memories[:k]:
            retrieved_results.append({
                'content': retrieve_memory.content,
                'keywords': retrieve_memory.keywords,
                'tags': retrieve_memory.tags,
                'category': retrieve_memory.category,
                'timestamp': retrieve_memory.timestamp
            })

        return MemoryResponse(success=True, search_results=retrieved_results)

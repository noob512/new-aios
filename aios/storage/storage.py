import os
import json
import pickle

import zlib

from .filesystem.lsfs import LSFS

from cerebrum.storage.apis import StorageResponse

class StorageManager:
    def __init__(self, root_dir, use_vector_db=True, filesystem_type="lsfs"):
        # 保存是否使用向量数据库的配置标志
        self.use_vector_db = use_vector_db
        # 保存文件系统类型配置（例如 "lsfs"）
        self.filesystem_type = filesystem_type
        # 保存根目录路径
        self.root_dir = root_dir
        # 创建根目录，如果不存在则创建 (exist_ok=True 避免目录已存在时抛出异常)
        os.makedirs(self.root_dir, exist_ok=True)
        # 检查文件系统类型是否为 "lsfs"
        if filesystem_type == "lsfs":
            # 如果是 "lsfs"，则创建 LSFS 文件系统实例
            # 将根目录和是否使用向量数据库的标志传递给 LSFS 构造函数
            self.filesystem = LSFS(root_dir, use_vector_db)
        
    def address_request(self, agent_request):
        result = self.filesystem.address_request(agent_request)
        # Normalize result to string format for StorageResponse
        if isinstance(result, (dict, list, tuple)):
            try:
                result_str = json.dumps(result)
            except:
                result_str = str(result)
            # Empty list/tuple should show a meaningful message
            if isinstance(result, (list, tuple)) and len(result) == 0:
                result_str = "No documents found"
        elif result is None:
            result_str = "Operation completed with no result"
        elif result == "":
            result_str = "Operation completed with empty result"
        else:
            result_str=str(result)

        return StorageResponse(
            response_message=result_str,
            finished=True
        )

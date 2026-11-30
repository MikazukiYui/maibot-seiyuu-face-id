from typing import ClassVar, Literal
from maibot_sdk import Field, PluginConfigBase

class PluginSettings(PluginConfigBase):
    __ui_label__: ClassVar[str] = '群聊开关'
    config_version: str = Field(default='1.0.0', description='配置版本。可在本插件设置中调整。', json_schema_extra={'label': '配置版本', 'i18n': {'zh_CN': {'label': '配置版本'}}, 'hint': '配置版本。可在本插件设置中调整。'})
    enabled: bool = Field(default=True, description='启用功能。关闭后停止对应后台功能。', json_schema_extra={'label': '启用功能', 'i18n': {'zh_CN': {'label': '启用功能'}}, 'hint': '启用功能。关闭后停止对应后台功能。'})
    groups: list[str] = Field(default_factory=list, description='允许识图的 QQ 群号。仅处理列表内群聊图片。', json_schema_extra={'label': '允许识图的 QQ 群号', 'i18n': {'zh_CN': {'label': '允许识图的 QQ 群号'}}, 'hint': '允许识图的 QQ 群号。仅处理列表内群聊图片。'})

class InferenceSettings(PluginConfigBase):
    __ui_label__: ClassVar[str] = '本地模型'
    model: Literal['buffalo_s', 'buffalo_l'] = Field(default='buffalo_l', description='人脸权重。可在本插件设置中调整。', json_schema_extra={'label': '人脸权重', 'i18n': {'zh_CN': {'label': '人脸权重'}}, 'hint': '人脸权重。可在本插件设置中调整。'})
    provider: Literal['auto', 'cpu', 'cuda', 'directml'] = Field(default='auto', description='推理后端。可在本插件设置中调整。', json_schema_extra={'label': '推理后端', 'i18n': {'zh_CN': {'label': '推理后端'}}, 'hint': '推理后端。可在本插件设置中调整。'})
    det_size: int = Field(default=416, ge=160, le=800, multiple_of=32, description='初检分辨率。可在本插件设置中调整。', json_schema_extra={'label': '初检分辨率', 'i18n': {'zh_CN': {'label': '初检分辨率'}}, 'hint': '初检分辨率。可在本插件设置中调整。'})
    cpu_threads: int = Field(default=4, ge=1, le=16, description='CPU 线程数。可在本插件设置中调整。', json_schema_extra={'label': 'CPU 线程数', 'i18n': {'zh_CN': {'label': 'CPU 线程数'}}, 'hint': 'CPU 线程数。可在本插件设置中调整。'})
    threshold: float = Field(default=0.5, ge=0.0, le=1.0, description='确定识别阈值。保留 0.50 高置信度标准。', json_schema_extra={'label': '确定识别阈值', 'i18n': {'zh_CN': {'label': '确定识别阈值'}}, 'hint': '确定识别阈值。保留 0.50 高置信度标准。'})
    margin: float = Field(default=0.075, ge=0.0, le=0.5, description='确定识别分差。可在本插件设置中调整。', json_schema_extra={'label': '确定识别分差', 'i18n': {'zh_CN': {'label': '确定识别分差'}}, 'hint': '确定识别分差。可在本插件设置中调整。'})
    max_wait_ms: int = Field(default=170, ge=30, le=1200, description='群消息总等待预算（毫秒）。超出预算不阻塞群聊。', json_schema_extra={'label': '群消息总等待预算（毫秒）', 'i18n': {'zh_CN': {'label': '群消息总等待预算（毫秒）'}}, 'hint': '群消息总等待预算（毫秒）。超出预算不阻塞群聊。'})
    max_images: int = Field(default=3, ge=1, le=8, description='每条消息最多图片数。可在本插件设置中调整。', json_schema_extra={'label': '每条消息最多图片数', 'i18n': {'zh_CN': {'label': '每条消息最多图片数'}}, 'hint': '每条消息最多图片数。可在本插件设置中调整。'})
    max_faces: int = Field(default=8, ge=1, le=30, description='每张图片最多人脸数。可在本插件设置中调整。', json_schema_extra={'label': '每张图片最多人脸数', 'i18n': {'zh_CN': {'label': '每张图片最多人脸数'}}, 'hint': '每张图片最多人脸数。可在本插件设置中调整。'})
    max_image_mb: int = Field(default=8, ge=1, le=16, description='图片大小上限（MB）。可在本插件设置中调整。', json_schema_extra={'label': '图片大小上限（MB）', 'i18n': {'zh_CN': {'label': '图片大小上限（MB）'}}, 'hint': '图片大小上限（MB）。可在本插件设置中调整。'})

    adaptive_detection: bool = Field(default=True, description='启用大图 640 分辨率复检', json_schema_extra={'label': '启用大图 640 分辨率复检', 'i18n': {'zh_CN': {'label': '启用大图 640 分辨率复检'}}, 'hint': '启用大图 640 分辨率复检'})
    gray_enabled: bool = Field(default=True, description='启用疑似候选弱提示', json_schema_extra={'label': '启用疑似候选弱提示', 'i18n': {'zh_CN': {'label': '启用疑似候选弱提示'}}, 'hint': '启用疑似候选弱提示'})
    gray_threshold: float = Field(default=0.43, ge=0.0, le=1.0, description='疑似候选最低相似度', json_schema_extra={'label': '疑似候选最低相似度', 'i18n': {'zh_CN': {'label': '疑似候选最低相似度'}}, 'hint': '疑似候选最低相似度'})
    gray_margin: float = Field(default=0.05, ge=0.0, le=0.5, description='疑似候选最小分差', json_schema_extra={'label': '疑似候选最小分差', 'i18n': {'zh_CN': {'label': '疑似候选最小分差'}}, 'hint': '疑似候选最小分差'})

class FallbackSettings(PluginConfigBase):
    __ui_label__: ClassVar[str] = '搜图兜底'
    enabled: bool = Field(default=False, description='启用功能。关闭后停止对应后台功能。', json_schema_extra={'label': '启用功能', 'i18n': {'zh_CN': {'label': '启用功能'}}, 'hint': '启用功能。关闭后停止对应后台功能。'})
    cooldown_seconds: int = Field(default=180, ge=60, le=86400, description='外部搜图冷却（秒）。可在本插件设置中调整。', json_schema_extra={'label': '外部搜图冷却（秒）', 'i18n': {'zh_CN': {'label': '外部搜图冷却（秒）'}}, 'hint': '外部搜图冷却（秒）。可在本插件设置中调整。'})

class ConsoleSettings(PluginConfigBase):
    __ui_label__: ClassVar[str] = '本地管理台'
    enabled: bool = Field(default=True, description='启用本地管理台（仅绑定 127.0.0.1）', json_schema_extra={'label': '启用本地管理台（仅绑定 127.0.0.1）', 'i18n': {'zh_CN': {'label': '启用本地管理台（仅绑定 127.0.0.1）'}}, 'hint': '启用本地管理台（仅绑定 127.0.0.1）'})
    port: int = Field(default=18767, ge=1024, le=65535, description='本地管理台端口', json_schema_extra={'label': '本地管理台端口', 'i18n': {'zh_CN': {'label': '本地管理台端口'}}, 'hint': '本地管理台端口'})

class Settings(PluginConfigBase):
    __ui_label__: ClassVar[str] = '完整设置'
    __ui_order__: ClassVar[list[str]] = ['plugin', 'inference', 'fallback', 'console']
    plugin: PluginSettings = Field(default_factory=PluginSettings, description='插件开关。可在本插件设置中调整。', json_schema_extra={'label': '插件开关', 'i18n': {'zh_CN': {'label': '插件开关'}}, 'hint': '插件开关。可在本插件设置中调整。'})
    inference: InferenceSettings = Field(default_factory=InferenceSettings, description='识别参数。可在本插件设置中调整。', json_schema_extra={'label': '识别参数', 'i18n': {'zh_CN': {'label': '识别参数'}}, 'hint': '识别参数。可在本插件设置中调整。'})
    fallback: FallbackSettings = Field(default_factory=FallbackSettings, description='外部搜图兜底。可在本插件设置中调整。', json_schema_extra={'label': '外部搜图兜底', 'i18n': {'zh_CN': {'label': '外部搜图兜底'}}, 'hint': '外部搜图兜底。可在本插件设置中调整。'})
    console: ConsoleSettings = Field(default_factory=ConsoleSettings, description="仅本机可访问的管理台", json_schema_extra={"label":"本地管理台", "i18n":{"zh_CN":{"label":"本地管理台"}}})

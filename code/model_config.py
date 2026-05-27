# ===== model_config.py =====
"""
集中管理不同“角色”使用的大模型。

你只需要在这里改模型名字，其他代码都会自动跟着变。

注意：模型名字必须是你在 ai-gaochao 平台上真实可用的 model_id。
"""

# 默认模型（不显式指定时就用它）
DEFAULT_MODEL = "gpt-4o-mini"

# 用于生成原始 CoT 的教师模型集合（可以有多个，采样时随机选）
TEACHER_MODELS = [
    "gpt-4o-mini",
    # "gpt-4o-mini",  # 如果你的第三方平台支持，可以打开
]

# 显式化 CoT 的模型
EXPLICIT_MODEL = "gpt-4o-mini"  # 或 "gpt-4o-mini"

# 融合多个 CoT 的模型
FUSION_MODEL = "gpt-4o-mini"

# 作为 Judge 打分的模型集合（我们会对这些模型的打分取平均）
JUDGE_MODELS = [
    "gpt-4o-mini",
    # "gpt-4o-mini",
]

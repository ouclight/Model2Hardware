"""Reviewed-path vocabulary and plain-text lessons. No HTML, expressions or resource math."""

from dataclasses import dataclass
from string import Template

VERSION = "kimi3-learn-1"
BASE = "docs/M0_KIMI3_BASELINE.md"
OUTPUT = "docs/M2_F04_SEMANTICS_SPEC.md"
RESOURCES = "docs/M2_F09_RESOURCE_REVIEW.md"

GLOSSARY = {
    "Token": "分词器处理的文本单位。编号是查表用的索引。",
    "Decode": "根据当前编号和旧状态预测下一个编号，保存更新后的状态。",
    "Tensor": "按多个轴组织的数据。形状列出每个轴的长度。",
    "权重": "模型训练得到的参数，不同层通常有各自的参数。",
    "激活": "用当前输入算出的中间数据。",
    "AttnRes": "在同一个生成步内，按权重汇聚不同网络层的特征。",
    "prefix": "当前层块累积的特征。这里不指文本前缀。",
    "KDA": "结合短卷积历史和递推状态处理当前输入的注意力机制。",
    "MLA": "利用压缩键值缓存访问历史的注意力机制。",
    "FFN": "逐位置加工特征的前馈网络。",
    "MoE": "按输入选择一部分专家参与计算的网络。",
    "MAC": "一次乘加。当前口径下，每次乘加计两次浮点运算。",
    "BF16": "一种 16 位浮点格式。存储格式不能证明内部计算精度。",
}


@dataclass(frozen=True)
class Lesson:
    title: str
    text: str
    terms: tuple[str, ...]
    source: str = BASE

    def render(self, fields: dict[str, str]) -> str:
        return Template(self.text).substitute(fields)


OPERATORS = {
    "matmul": Lesson(
        "一列权重怎样给出一个数？",
        "把输入的一行与权重的一列逐项相乘并求和。每列产生一个输出值。"
        "这里输入行长为 ${width}，共有 ${columns} 列。一次乘加计两次浮点操作。",
        ("Tensor", "权重", "MAC"),
        "docs/M2_MODEL_ANALYSIS_SPEC.md",
    )
}

KIMI3 = {
    "decode": Lesson(
        "怎样产生下一个编号？",
        "已有 ${history} 个历史 Token。当前输入一个编号，根据保存的状态计算下一编号。"
        "单请求目标为 ${rate} Token/s，目标速度不代表实测速度。",
        ("Token", "Decode"),
    ),
    "embedding": Lesson(
        "编号如何变成向量？", "将编号作为索引，从嵌入表取出一行特征。", ("Token", "权重")
    ),
    "layers": Lesson(
        "经过一层就产生一个 Token 吗？",
        "全部 93 层共同处理当前位置。每层加工前面传来的特征，并更新自己的历史状态。",
        ("Token", "激活"),
    ),
    "final": Lesson(
        "怎样准备最终特征？",
        "汇聚层块和当前累积特征，再用 RMSNorm 调整尺度。",
        ("AttnRes", "prefix"),
    ),
    "head": Lesson(
        "怎样给候选编号打分？",
        "将最终特征投影到词表，每个编号得到一个分数。分数可以为负。",
        ("权重", "Token"),
        OUTPUT,
    ),
    "greedy": Lesson(
        "下一步从哪里开始？",
        "贪心选择得分最高的编号。若未结束，把选中的编号和新状态送入下一步。",
        ("Decode",),
        OUTPUT,
    ),
    "layer": Lesson(
        "这一层由什么组成？",
        "第 ${number} 层（源码 Layer ${index}）使用 ${attention} 和 ${ffn}。${boundary}",
        ("AttnRes", "FFN"),
    ),
    "before": Lesson(
        "为注意力准备输入",
        "利用当前累积特征和可用的历史层块。首层还没有旧层块。",
        ("prefix", "AttnRes"),
    ),
    "kda": Lesson("结合上文", "读取局部历史和递推状态，把注意力结果交给本层累加步骤。", ("KDA",)),
    "mla": Lesson("查询压缩缓存", "查询可访问历史和当前位置。有效缓存数据随上下文增长。", ("MLA",)),
    "add_attention": Lesson("更新累积特征", "将注意力增量加回当前累积特征。", ("prefix",)),
    "before_ffn": Lesson(
        "为什么再次汇聚？",
        "现在累积特征包含注意力输出，要重新为前馈网络准备输入。",
        ("AttnRes", "FFN"),
    ),
    "dense": Lesson("固定前馈网络", "每个位置经过同一组前馈投影，不做专家路由。", ("FFN",)),
    "moe": Lesson(
        "所有专家都参与吗？",
        "从 896 个路由专家中选择 16 个。选中专家的加权结果经处理后与共享分支相加。"
        "共享专家不参与上述选择。",
        ("MoE", "FFN"),
    ),
    "residual": Lesson(
        "交给后续模块", "将前馈结果累加回当前特征。最后一层之后进入输出处理。", ("prefix",)
    ),
    "qkv": Lesson(
        "为什么做三次投影？",
        "查询 Q 决定读什么，键 K 提供预测和更新线索，值 V 提供要写入的内容。",
        ("KDA", "权重"),
    ),
    "conv": Lesson(
        "利用附近的位置", "用宽度为 4 的短卷积结合近期数据，经过 SiLU，保留局部历史。", ("KDA",)
    ),
    "gate": Lesson(
        "旧信息保留多少？",
        "调整 Q、K 的长度，独立投影分支控制旧状态衰减和新信息写入。",
        ("KDA",),
    ),
    "delta": Lesson(
        "按误差修正",
        "用 K 从衰减后的状态预测 V，依据误差和门控更新状态，留给下一步。",
        ("KDA",),
    ),
    "readout": Lesson(
        "取回注意力结果",
        "用 Q 读取更新后的状态，按头归一化并门控，投影回主特征维度。",
        ("KDA",),
    ),
    "q": Lesson(
        "查询向量怎样形成？",
        "同一行输入与查询权重相乘。结果可按 96 头、每头 128 维理解。"
        "存储形状与逻辑形状分开看，维度顺序不同不能证明发生了复制。"
        "合并投影存在共享归属，节点小计不能当成 Q 独占量或真实 HBM 流量。",
        ("Tensor", "BF16", "MAC"),
        RESOURCES,
    ),
}

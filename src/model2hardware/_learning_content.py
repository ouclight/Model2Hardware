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

# Plain-language definitions for represented v20 operator codes. Do not infer a kernel
# implementation, operand order or physical transfer from a logical name.
OPERATOR_NOTES = {
    "active_slot_mapping": "把本步有效位置对应到缓存块和槽位，供后续读写找到数据。",
    "add": "对应元素相加，形状不同的输入可按广播规则对齐。y = a + b。",
    "add_scalar": "给输入加一个标量。例如把历史长度加一，得到含当前位置的长度。",
    "argmax": "返回最大得分的位置编号。编号与该位置的分数是两个不同的量。",
    "batched_matmul": "对每组矩阵分别做乘法，例如逐个注意力头计算 Yᵢ = Aᵢ Bᵢ。",
    "block_write": "保存当前累积特征，供同一生成步内后续层汇聚。",
    "cache_append": "将当前位置加入可用缓存。逻辑长度增加，不代表复制全部历史。",
    "cast": "将元素转换到目标数值类型，可能改变表示精度。是否独立写回取决于实现。",
    "concat": "沿指定的已有轴连接多段数据，其他轴保持匹配。",
    "dispatch": "按路由结果把输入分配到选中的专家槽位。此处只描述逻辑分发。",
    "divide": "对应元素相除。归一化时常用同一个分母缩放一组值。",
    "elementwise_add": "逐位置相加，例如把新产生的增量加回原有特征。",
    "embedding_lookup": "把 Token 编号当作行索引，从权重表取出对应特征向量。",
    "exp": "对每个元素计算指数函数 y = exp(x)，得到正的数学结果。",
    "expert_batched_matmul": "每个选中专家用自己的权重分别计算一组矩阵乘法。",
    "gather": "按给定索引选取输入中的元素或切片，输出顺序由索引决定。",
    "gather_weights": "选择本步所需的专家权重。选中的片段和全部驻留参数要分开看。",
    "identity": "逻辑上透传原值。是否移动数据取决于实际存储关系。",
    "matmul": "矩阵乘法 Y = XW。用 X 的一行和 W 的一列做点积，得到一个输出元素。",
    "mxfp4_group_decode": "用每组共享的缩放信息解释低位权重，供后续乘法使用。",
    "multiply": "按元素相乘，y = a × b。这里不做矩阵乘法中的求和。",
    "outer_product": "两个向量两两相乘生成矩阵，每个位置为 A[i,j] = u[i] × v[j]。",
    "paged_kv_read": "通过页表找到有效的键值缓存片段，为注意力提供历史信息。",
    "reduce_max": "沿指定轴保留每组最大值。与返回位置编号的 argmax 不同。",
    "reduce_mean": "沿指定轴把每组数求和再除以组内元素数，得到均值。",
    "reduce_sum": "沿指定轴把每组元素求和，y = Σ xᵢ。",
    "reshape": "重新组织轴的长度，元素总数不变。仅看形状不能判断是否发生复制。",
    "rsqrt": "计算平方根的倒数 y = 1 / √x，用于调整特征尺度。",
    "scale": "用缩放系数调整输入的大小，y = α × x。",
    "scenario_constant": "从当前场景读取已设定的值，例如历史 Token 数。",
    "sigmoid": "逐元素计算 1 / (1 + exp(−x))，常用于门控或打分。",
    "slice": "按范围取出一部分数据。切片可以与原数据共用存储。",
    "stack": "把多份形状匹配的输入沿新轴组织在一起，区分不同来源。",
    "state_matvec": "将状态矩阵与向量相乘，每行点积给出一个预测或读出分量。",
    "state_write": "把更新后的状态留给后续生成步。写入量和状态容量含义不同。",
    "subtract": "对应元素相减，y = a − b。例如用当前值减去预测值得到误差。",
    "tanh": "双曲正切将输入平滑映射到 −1 与 1 之间，保留输入的符号。",
    "topk_indices": "返回得分最高的 k 个位置编号，用来选择参与本步计算的专家。",
    "valid_prefix_mask": "标出注意力可以访问的有效位置，区分有效内容和填充。",
    "weight_view": "以新的轴顺序或范围引用已有权重，不能直接算成一份新权重。",
}

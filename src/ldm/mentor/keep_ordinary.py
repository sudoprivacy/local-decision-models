"""Opt-in two-lamp language study. No planner results, permissions or dispatch."""

from . import (
    keep_correction_overlap,
    keep_overlap,
    local_teacher,
    pair_coverage,
    pair_instruction,
)

# All examples use unrelated names. Each question sees its own instructions and
# the caller's original words, never other answers, a plan, or device states.
_DETAILS = {
    pair_instruction.ROLES: """
逐个对象区分要求灯灭与不干预。即使不知道灯目前亮不亮，也能判断“不用管、不用调、还是老样子”是保持，不能改成关闭。
逐字抄录原话里的设备。不要把当前房间的登记表照搬到“涉及设备”，不准加上没有提及的灯名。""",
    pair_instruction.WHEN: """
把人对目标状态的要求同现状描述区分开。「壁灯不动，我要台灯亮着」是交办。「台灯亮着吗」和「我看到台灯亮着」是非交办。仅描述喜好、假设或解释用法也不是委托。""",
    pair_coverage.SPEECH: """
引用咨询要有把话当作材料的语境。省略主语、没有“请”、没有句号的指令仍可直接交办。比如「吊灯关了吧，壁灯别动」是委托，「解释一下吊灯关了吧，壁灯别动这句话」是引用咨询。""",
}


def begin(text, pool, *, complete=local_teacher._complete):
    return keep_correction_overlap.begin(text, pool, complete=complete, ordinary=_DETAILS)


def serve(source, sink):
    keep_overlap.serve(source, sink, begin=begin)

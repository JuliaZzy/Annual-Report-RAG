"""段落拼接用的分词。

DeepDOC 原版用 huqie + datrie。datrie 在 Windows 上通常要本机编译，
这里用项目里已有的 jieba。版面、OCR、表格模型不走这条分词。
"""

import jieba


def tokenize(line):
    return " ".join(tok for tok in jieba.cut(line or "") if tok.strip())


def tag(token):
    return "n"


def is_chinese(char):
    if not char:
        return False
    return "\u4e00" <= char[0] <= "\u9fa5"


def fine_grained_tokenize(tokens):
    return tokens


def freq(token):
    return 0

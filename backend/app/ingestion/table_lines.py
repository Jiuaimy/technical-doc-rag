import re


MARKDOWN_TABLE_LINE = re.compile(r"^[ \t]*\|[^\r\n]*\|[ \t]*$", re.MULTILINE)
TABLE_SEPARATOR = re.compile(r"[| :\t-]+")

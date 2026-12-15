"""Dimension parsing and conversion are deterministic, outside the language model."""
from fractions import Fraction
import math
import re


def number(text):
    return sum(float(Fraction(v)) for v in text.strip().split())


def dimension_mm(text):
    if not text:
        raise ValueError('Missing printed dimension')
    value = text.strip().lower().replace('′', "'").replace('’', "'").replace('″', '"').replace('“', '"').replace('”', '"')
    value = re.sub(r'\b(feet|foot|ft)\b', "'", value)
    value = re.sub(r'\b(inches|inch|in)\b', '"', value).strip()
    for symbol, fraction in [('¼','1/4'),('½','1/2'),('¾','3/4'),('⅛','1/8'),('⅜','3/8'),('⅝','5/8'),('⅞','7/8')]:
        value = value.replace(symbol, ' '+fraction)
    value = re.sub(r'(\d)-(\d+/\d+)', r'\1 \2', value)
    value = value.strip()
    metric = re.fullmatch(r'(\d+(?:\.\d+)?)\s*(mm|cm|m)', value)
    if metric:
        result = float(metric[1]) * {'mm': 1, 'cm': 10, 'm': 1000}[metric[2]]
    else:
        imperial = re.fullmatch(r"(?:(\d+(?:\.\d+)?)\s*'\s*-?\s*)?(?:(\d+(?:\.\d+)?(?:\s+\d+/\d+)?|\d+/\d+)\s*\")?", value)
        if not imperial or not any(imperial.groups()):
            raise ValueError('Dimension needs explicit feet/inches or metric units')
        result = ((float(imperial[1])*12 if imperial[1] else 0) + (number(imperial[2]) if imperial[2] else 0))*25.4
    if result <= 0 or not math.isfinite(result):
        raise ValueError('Dimension must be positive')
    return result


# Match the same explicit units accepted by dimension_mm, longest forms first.
DIMENSION = re.compile(r"\d+(?:\.\d+)?\s*(?:['′’]|(?:feet|foot|ft)\b)\s*-?\s*\d+(?:\.\d+)?(?:[\s-]+\d+/\d+)?\s*(?:[\"″”]|(?:inches|inch|in)\b)"
                       r"|\d+(?:\.\d+)?\s*(?:['′’]|(?:feet|foot|ft)\b)"
                       r"|\d+(?:\.\d+)?(?:[\s-]+\d+/\d+)?\s*(?:[\"″”]|(?:inches|inch|in)\b)"
                       r"|\d+/\d+\s*(?:[\"″”]|(?:inches|inch|in)\b)|\d+(?:\.\d+)?\s*(?:mm|cm|m)\b", re.I)


def dimension_in(text):
    """(dimension text, mm) for a text that is, or contains exactly one, explicit-unit dimension."""
    try:
        return text.strip(), dimension_mm(text)
    except ValueError:
        found = list(dict.fromkeys(m.group().strip() for m in DIMENSION.finditer(text)))
        if len(found) != 1:
            raise ValueError('Cell needs exactly one dimension with explicit units')
        return found[0], dimension_mm(found[0])


def scale_ratio(label):
    if re.search(r'N\.?\s*T\.?\s*S\.?|NOT\s+TO\s+SCALE', label, re.I):
        raise ValueError('View is not to scale')
    value = re.sub(r'^\s*SCALE\s*:?\s*', '', label, flags=re.I).strip()
    ratio = re.fullmatch(r'1\s*:\s*(\d+(?:\.\d+)?)', value)
    if ratio:
        result = float(ratio[1])
    elif '=' in value:
        paper, real = value.split('=', 1)
        result = dimension_mm(real) / dimension_mm(paper)
    else:
        raise ValueError('Unrecognized local scale')
    if result <= 0:
        raise ValueError('Invalid scale ratio')
    return result


def vector(a, b, page):
    return ((b['x']-a['x'])*page['width_pt'], (b['y']-a['y'])*page['height_pt'])


def distance(a, b, page):
    return math.hypot(*vector(a, b, page))

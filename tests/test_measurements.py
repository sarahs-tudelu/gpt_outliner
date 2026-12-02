import pytest

from canopy.measure import DIMENSION, dimension_in, dimension_mm, scale_ratio


@pytest.mark.parametrize('text,mm', [('20\'-0"',6096), ('1\'-2 1/4"',361.95), ('6"',152.4),
    ('1/4"',6.35), ('1200 mm',1200), ('2.4m',2400), ('90cm',900), ('6′ 3″',1905), ('1\'-2-1/4"',361.95), ('1½"',38.1)])
def test_dimensions(text, mm):
    assert dimension_mm(text) == pytest.approx(mm)


@pytest.mark.parametrize('label,ratio', [('1/4" = 1\'-0"',48), ('1/8"=1\'-0"',96), ('1:100',100), ('SCALE: 1:50',50), ('1" = 20\'-0"',240)])
def test_scales(label, ratio):
    assert scale_ratio(label) == pytest.approx(ratio)


@pytest.mark.parametrize('text', ['NTS', 'NOT TO SCALE', '1:0', 'unknown'])
def test_invalid_scales_rejected(text):
    with pytest.raises(ValueError):
        scale_ratio(text)


def test_dimension_in_finds_exactly_one_dimension_in_printed_text():
    assert dimension_in('- 8" THICK CANOPY') == ('8"', pytest.approx(203.2))
    assert dimension_in("6' - 4\"")[1] == pytest.approx(1930.4)
    assert [m.group() for m in DIMENSION.finditer("B/ BEAM 10' - 6\" AFF")] == ["10' - 6\""]
    for text in ['NO DIMENSION', '8" AND 10"']:
        with pytest.raises(ValueError):
            dimension_in(text)

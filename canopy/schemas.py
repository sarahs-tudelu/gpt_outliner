from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class Record(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Point(Record):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


ViewKind = Literal['elevation', 'plan', 'section', 'detail', 'schedule', 'other']


# The take-off: one model conversation reads the whole set and cites a source for every value.
# Regions carry no positive-area validator: one malformed box must not discard a long conversation's result;
# the server checks every citation instead.
class Region(Record):
    x0: float = Field(ge=0, le=1)
    y0: float = Field(ge=0, le=1)
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)


class Citation(Record):
    page: int = Field(ge=1)
    text: str
    box: Region


class TakeoffDimension(Record):
    value: str
    # levels: a height taken as the difference between two printed level marks (source = upper mark, lower = lower mark).
    method: Literal['printed', 'schedule', 'scaled', 'levels']
    source: Citation
    lower: Citation | None
    row_tag: Citation | None
    scale: Citation | None
    start: Point | None
    end: Point | None
    calibration_start: Point | None
    calibration_end: Point | None
    basis: str
    shared_scope: Citation | None = None


class TakeoffView(Record):
    page: int = Field(ge=1)
    kind: ViewKind
    title: str
    box: Region


class PostCount(Record):
    count: int = Field(ge=0)
    page: int = Field(ge=1)
    box: Region
    basis: str


class TakeoffCanopy(Record):
    name: str
    scope: Literal['proposed', 'existing', 'unknown'] = Field(default='unknown',
        description='Proposed is requested new work. Existing is a retained structure to remain, not a new product. '
                    'Use unknown when the drawings do not establish the work scope; explain it in notes.')
    # Tudelu sells canopies and pergolas; the Builder sends each drawing with one of them as its project type.
    product: Literal['canopy', 'pergola']
    canopy_type: Literal['hanger_rod', 'post_supported', 'cantilever', 'sunshade', 'awning', 'other', 'unknown']
    tag: str | None
    location: str
    mounting: Literal['building-mounted', 'column-mounted', 'freestanding']
    support: str
    views: list[TakeoffView]
    width: TakeoffDimension | None
    projection: TakeoffDimension | None
    fascia: TakeoffDimension | None
    # Pergolas only (null for canopies): clear height, posts, and the optional slat/louver/rafter spacing.
    height: TakeoffDimension | None
    posts: PostCount | None
    spacing: TakeoffDimension | None
    notes: str
    # A repeated installation of an identical type: the number of the earlier entry (first entry = 1) whose type values
    # it shares. The server copies them into this entry (canopy/takeoff.py expand_repeats), so the model writes each
    # type's citations once instead of once per installation.
    same_as: int | None = Field(default=None, ge=1)
    # Connected roofs the drawings give different widths, depths or levels: each portion is its own entry, and all share
    # this installation name. A portion is never merged into another item (canopy/takeoff.py merge_depictions).
    portion_of: str | None = None


class TakeoffExclusion(Record):
    description: str
    reason: str


class Takeoff(Record):
    canopies: list[TakeoffCanopy]
    excluded: list[TakeoffExclusion]
    warnings: list[str]


class ReviewFix(Record):
    """A value the backup reviewer found for a canopy the first pass left unresolved or unverified."""
    canopy: int = Field(ge=1)  # the canopy's number in the review list (C-01 = 1)
    field: Literal['width', 'projection', 'fascia', 'height', 'spacing']
    dimension: TakeoffDimension | None
    note: str


class ReviewPosts(Record):
    canopy: int = Field(ge=1)
    posts: PostCount


class TakeoffReview(Record):
    fixes: list[ReviewFix]
    posts: list[ReviewPosts]
    notes: list[str]


class FeatureIssue(Record):
    index: int = Field(ge=0)
    disposition: Literal['resolved', 'informational', 'unresolved']
    reason: str
    pages: list[int]


class SystemFeatures(Record):
    system_id: str
    identity_confirmed: bool
    identity_basis: str
    canopy: TakeoffCanopy
    issue_resolutions: list[FeatureIssue]
    remaining_blockers: list[str]


class FeatureCompletion(Record):
    systems: list[SystemFeatures]

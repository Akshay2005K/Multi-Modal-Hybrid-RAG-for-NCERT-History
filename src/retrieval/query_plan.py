"""Conservative chapter routing and decomposition for NCERT questions."""
from dataclasses import dataclass
import re

from src.schema import Grade

ChapterKey = tuple[Grade, int]
COMPARISON = re.compile(r"\b(?:compar\w*|contrast\w*|differ\w*|similar\w*|versus|vs\.?)\b", re.I)
TOPIC_STOP = r"(?:writing|calendars?|time[\s-]?reckoning|trade|trade networks|religion|architecture)"
TOPICS = re.compile(rf"\b(?P<left>{TOPIC_STOP})\s+(?:and|as well as)\s+(?P<right>{TOPIC_STOP})\b", re.I)
SECOND_CLAUSE = re.compile(r"(?:[?;]\s*|,?\s+and\s+)(?=(?:what|why|how|which|who|when|where)\b)", re.I)

CHAPTERS: tuple[tuple[ChapterKey, str, str], ...] = (
    ((11, 1), r"mesopotamia\w*|cuneiform|uruk|euphrates|sumer\w*|zimri[\s-]?lim|\bMari\b", "Mesopotamia"),
    ((11, 2), r"roman empire|imperial rome|romans|pax romana|third.century crisis|roman provinc\w*", "Roman Empire"),
    ((11, 3), r"mongol\w*|genghis khan|qubilai khan", "Mongol Empire"),
    ((11, 4), r"feudal manor|feudalism|serfs?|three orders", "European feudal society"),
    ((11, 5), r"renaissance|humanis[mt]\w*", "Renaissance Europe"),
    ((11, 6), r"terra nullius|displacing indigenous peoples", "Indigenous displacement"),
    ((11, 7), r"meiji|tokugawa|fukuzawa", "modern Japan"),
    ((12, 1), r"harapp\w*|indus valley|mohenjo[\s-]?daro|dholavira|meluhha", "Harappan civilisation"),
    ((12, 2), r"maury\w*|ashoka\w*|asoka\w*|mahajanapada\w*|kushana\w*|punch.marked coins", "early Indian states"),
    ((12, 3), r"patrilin\w*|manusmriti|mahabharata", "early Indian kinship"),
    ((12, 4), r"sanchi|amaravati|stupa\w*", "early Indian religious monuments"),
    ((12, 5), r"al[\s-]?biruni|ibn battuta|bernier", "travellers in India"),
    ((12, 6), r"virashaiva\w*|lingayat\w*|bhakti|sufi\w*", "Bhakti and Sufi traditions"),
    ((12, 7), r"vijayanagara|hampi|virupaksha|vitthala", "Vijayanagara"),
    ((12, 8), r"mughal\w*|mansabdar\w*|ain.i.akbari", "Mughal agrarian society"),
    ((12, 9), r"permanent settlement|fifth report|deccan riots|santhal\w*", "colonial agrarian society"),
    ((12, 10), r"1857|greased cartridges|rebels and the raj", "the revolt of 1857"),
    ((12, 11), r"gandhi|salt march|dandi|quit india", "Gandhi and the national movement"),
    ((12, 12), r"constituent assembly|objectives resolution|framing the constitution", "the Indian Constitution"),
)

EXPANSIONS = (
    (r"numismat\w*|coinage", "coins punch-marked coins coins as historical evidence"),
    (r"calendars?|time[\s-]?reckoning", "calendar reckoning time lunar months seven-day week astronomy"),
    (r"cuneiform|writing", "writing clay tablets signs scribes record keeping"),
    (r"harapp\w*|indus valley", "Harappan Indus Valley civilisation"),
    (r"harapp\w*.*\b(?:trad\w*|exchange)\b|\b(?:trad\w*|exchange)\b.*harapp", "seals weights Meluhha raw materials trade"),
    (r"maury\w*|ashoka\w*|asoka\w*", "Mauryan empire Asoka Ashoka inscriptions dhamma provinces"),
    (r"sulh.i.kul", "universal peace Mughal Akbar religious tolerance"),
)

@dataclass(frozen=True)
class Subquery:
    question: str
    chapters: tuple[ChapterKey, ...] = ()

    @property
    def keywords(self) -> str:
        extra = [terms for pattern, terms in EXPANSIONS
                 if re.search(rf"\b(?:{pattern})\b", self.question, re.I)]
        return " ".join([self.question, *extra])


def anchors(question: str) -> list[tuple[ChapterKey, str]]:
    hits = []
    for chapter, pattern, label in CHAPTERS:
        match = re.search(rf"\b(?:{pattern})\b", question, re.I)
        if match:
            hits.append((match.start(), chapter, label))
    return [(chapter, label) for _, chapter, label in sorted(hits)]


def plan_query(question: str) -> list[Subquery]:
    """Keep uncertain questions broad and split only recognisable structures."""
    matches = anchors(question)
    if len(matches) == 2 and COMPARISON.search(question):
        return [Subquery(f"{label}. Evidence for this side of: {question}", (chapter,))
                for chapter, label in matches]

    clauses = [clause.strip(" ,;?") for clause in SECOND_CLAUSE.split(question)]
    if 1 < len(clauses) <= 3:
        inherited = tuple(chapter for chapter, _ in matches) if len(matches) == 1 else ()
        return [Subquery(clause + "?", tuple(chapter for chapter, _ in anchors(clause)) or inherited)
                for clause in clauses if clause]

    topics = TOPICS.search(question)
    if topics:
        return [Subquery(question[:topics.start()] + topics[group] + question[topics.end():],
                         tuple(chapter for chapter, _ in matches))
                for group in ("left", "right")]

    return [Subquery(question, tuple(chapter for chapter, _ in matches) if len(matches) == 1 else ())]

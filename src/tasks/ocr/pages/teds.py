from collections.abc import Sequence
from itertools import accumulate

from rapidfuzz.distance import Levenshtein

from tasks.ocr.pages.markup import Cell, Table, tables

type Postorder = tuple[list[Cell | str], list[int]]


def postorder(rows: Sequence[Sequence[Cell]]) -> Postorder:
    labels: list[Cell | str] = []
    leftmost: list[int] = []
    for row in rows:
        first = len(labels)
        labels += [*row, "row"]
        leftmost += [*range(first, first + len(row)), first]
    return [*labels, "table"], [*leftmost, 0]


def rename_cost(one: Cell | str, other: Cell | str) -> float:
    if isinstance(one, tuple) and isinstance(other, tuple) and one[:2] == other[:2]:
        return Levenshtein.normalized_distance(one[2], other[2])
    return float(one != other)


def keyroots(leftmost: Sequence[int]) -> list[int]:
    return sorted({first: index for index, first in enumerate(leftmost)}.values())


def tree_edit_distance(one: Postorder, other: Postorder) -> float:
    (labels, leftmost), (others, other_leftmost) = one, other
    trees = [[0.0] * len(others) for _ in labels]
    for root in keyroots(leftmost):
        for other_root in keyroots(other_leftmost):
            top, start = leftmost[root], other_leftmost[other_root]
            forest = [
                [float(x + y) for y in range(other_root - start + 2)] for x in range(root - top + 2)
            ]
            for x in range(top, root + 1):
                for y in range(start, other_root + 1):
                    whole = leftmost[x] == top and other_leftmost[y] == start
                    if whole:
                        matched = forest[x - top][y - start] + rename_cost(labels[x], others[y])
                    else:
                        matched = forest[leftmost[x] - top][other_leftmost[y] - start] + trees[x][y]
                    deleted = forest[x - top][y - start + 1] + 1
                    inserted = forest[x - top + 1][y - start] + 1
                    forest[x - top + 1][y - start + 1] = min(deleted, inserted, matched)
                    if whole:
                        trees[x][y] = forest[x - top + 1][y - start + 1]
    return trees[-1][-1]


def table_score(found: Table, wanted: Table) -> float:
    one, other = postorder(found), postorder(wanted)
    nodes = max(len(one[0]), len(other[0])) - 1
    return 1 - tree_edit_distance(one, other) / nodes


def best_total_in_order(fewer: Sequence[Table], more: Sequence[Table]) -> float:
    spare = len(more) - len(fewer)
    totals = [0.0] * (spare + 1)
    for index, table in enumerate(fewer):
        choices = zip(totals, more[index : index + spare + 1], strict=True)
        paired = (total + table_score(table, partner) for total, partner in choices)
        totals = list(accumulate(paired, max))
    return totals[-1]


def teds(prediction: str, reference: str) -> float | None:
    expected = tables(reference)
    if not expected:
        return None
    fewer, more = sorted((tables(prediction), expected), key=len)
    return best_total_in_order(fewer, more) / len(more)

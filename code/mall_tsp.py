"""
KL East Mall shopping trip planner: approximation for the Metric Travelling Salesman Problem.

A shopper enters KL East Mall (Kuala Lumpur) with a shopping list, visits every shop needed once,
and returns to the entrance. The program finds a short walking route.

Run:
    python mall_tsp.py                      the example trip used in the report
    python mall_tsp.py --ask                type your own shopping list
    python mall_tsp.py --items "milk, jeans" --browse "Muji"
    python mall_tsp.py --no-plot            skip drawing the map

The map is saved as route.png beside this file. Only the map needs an extra package (matplotlib).
"""

import argparse
import heapq
from itertools import permutations
from pathlib import Path
from typing import NamedTuple


class Shop(NamedTuple):
    level: str
    side: str               # of the walkway: "north" or "south"
    x: int                  # metres from the west end of the mall
    unit: str
    items: list


ENTRANCE = "Entrance"       # the pedestrian bridge on level G2
LEVELS = ["LG", "G1", "G2", "G3"]

# Shops, units and positions: floor plans at simedarbyproperty.com/malls/kleast-mall (December 2026),
# scaled to the building's length on OpenStreetMap (252 m). The items are examples, not checked.
SHOPS = {
    ENTRANCE:            Shop("G2", "south", 13, "bridge", []),
    'Toys"R"Us':         Shop("LG", "north", 54, "LG-22", ["toy car", "board game"]),
    "F.O.S":             Shop("LG", "north", 86, "LG-17", ["t-shirt", "shorts"]),
    "Watsons":           Shop("LG", "north", 100, "LG-16", ["face wash", "shampoo"]),
    "Babyshop":          Shop("LG", "north", 125, "LG-10", ["baby clothes"]),
    "Fipper":            Shop("LG", "north", 174, "LG-05", ["slippers"]),
    "Jaya Grocer":       Shop("LG", "north", 206, "LG-01", ["milk", "rice", "fruit"]),
    "Sushi Zanmai":      Shop("LG", "south", 130, "LG-32", ["sushi"]),
    "Subway":            Shop("LG", "south", 152, "LG-37", ["sandwich"]),
    "Kapten Batik":      Shop("G1", "north", 71, "G1-19", ["batik shirt"]),
    "JD Sports":         Shop("G1", "north", 100, "G1-13", ["hoodie", "cap"]),
    "Levi's":            Shop("G1", "north", 122, "G1-11", ["jeans", "belt"]),
    "Muji":              Shop("G1", "north", 203, "G1-01A", ["notebook", "pen"]),
    "Charles & Keith":   Shop("G1", "south", 121, "G1-33", ["handbag"]),
    "Habib":             Shop("G1", "south", 143, "G1-35", ["ring", "necklace"]),
    "Decathlon":         Shop("G2", "north", 90, "G2-17", ["football", "water bottle"]),
    "Skechers":          Shop("G2", "north", 122, "G2-15", ["running shoes"]),
    "Harvey Norman":     Shop("G2", "north", 201, "G2-01", ["rice cooker", "lamp"]),
    "Cafe Chef Wan":     Shop("G2", "south", 45, "G2-26", ["lunch"]),
    "Guardian":          Shop("G2", "south", 66, "G2-29", ["vitamins"]),
    "HLA":               Shop("G2", "south", 143, "G2-38", ["jacket"]),
    "Mi Store":          Shop("G3", "north", 99, "G3-17", ["power bank"]),
    "Samsung":           Shop("G3", "north", 150, "G3-11", ["phone case", "charger"]),
    "Tempur":            Shop("G3", "north", 186, "G3-06", ["pillow"]),
    "GSC":               Shop("G3", "south", 77, "G3-18", ["movie ticket"]),
    "Machines":          Shop("G3", "south", 114, "G3-21", ["earphones"]),
    "Vans":              Shop("G3", "south", 169, "G3-28", ["sneakers"]),
}
# Only LG has two walkways. The passages join them: (x on the north one, x on the south one, metres).
PASSAGES = [(54, 78, 22), (88, 102, 19), (132, 132, 28), (171, 168, 22), (206, 195, 22)]
ESCALATORS = [(90, "north"), (132, "south"), (195, "south")]    # x, and the walkway on LG
ESCALATOR_COST = 20         # one level up or down, counted as metres of walking
WALKING_SPEED = 70          # metres per minute
BRUTE_FORCE_LIMIT = 10      # stops; one more stop would take about 10 times longer

EXAMPLE_ITEMS = ["notebook", "running shoes", "milk", "toy car", "face wash", "jeans", "phone case"]
EXAMPLE_BROWSE = ["Harvey Norman", "Habib"]


def walkway(level, side):
    """The walkway a shop is on. Outside LG, both sides share one."""
    return (level, side) if level == "LG" else (level, "both")


def build_mall():
    """Return the mall as a graph: graph[place][neighbour] = metres."""
    graph = {}
    on_walkway = {}         # the places along each walkway, as (x, place)

    def connect(a, b, metres):
        graph.setdefault(a, {})[b] = metres
        graph.setdefault(b, {})[a] = metres

    def point(level, side, x):
        """A passage or escalator landing on a walkway."""
        place = (*walkway(level, side), x)
        on_walkway.setdefault(place[:2], set()).add((x, place))
        return place

    for name, shop in SHOPS.items():
        on_walkway.setdefault(walkway(shop.level, shop.side), set()).add((shop.x, name))
    for north_x, south_x, metres in PASSAGES:
        connect(point("LG", "north", north_x), point("LG", "south", south_x), metres)
    for x, side in ESCALATORS:
        for lower, upper in zip(LEVELS, LEVELS[1:]):
            connect(point(lower, side, x), point(upper, side, x), ESCALATOR_COST)
    for places in on_walkway.values():
        in_order = sorted(places, key=lambda place: place[0])
        for (x1, a), (x2, b) in zip(in_order, in_order[1:]):
            connect(a, b, x2 - x1)
    return graph


def shortest_paths(graph, start):
    """Dijkstra: the shortest distance from start to every place, and the path back."""
    distance = {start: 0}
    previous = {}
    queue = [(0, 0, start)]
    pushed = 1              # breaks ties, so the heap never compares place names
    while queue:
        so_far, _, place = heapq.heappop(queue)
        if so_far > distance[place]:
            continue
        for neighbour, metres in graph[place].items():
            new_distance = so_far + metres
            if new_distance < distance.get(neighbour, float("inf")):
                distance[neighbour] = new_distance
                previous[neighbour] = place
                heapq.heappush(queue, (new_distance, pushed, neighbour))
                pushed += 1
    return distance, previous


def distance_matrix(graph, stops):
    """d[i][j] = shortest walking distance between stops i and j."""
    rows = [shortest_paths(graph, stop)[0] for stop in stops]
    return [[row[stop] for stop in stops] for row in rows]


def is_metric(d):
    """True if d is symmetric and obeys d(i,k) <= d(i,j) + d(j,k)."""
    n = range(len(d))
    return (all(d[i][j] == d[j][i] for i in n for j in n)
            and all(d[i][k] <= d[i][j] + d[j][k] for i in n for j in n for k in n))


def prim_mst(d):
    """Minimum spanning tree: a list of edges (tree stop, new stop, metres)."""
    # For each stop outside the tree, the tree stop closest to it
    nearest = {stop: 0 for stop in range(1, len(d))}
    edges = []
    while nearest:
        new = min(nearest, key=lambda stop: d[nearest[stop]][stop])
        parent = nearest.pop(new)
        edges.append((parent, new, d[parent][new]))
        for stop in nearest:
            if d[new][stop] < d[nearest[stop]][stop]:
                nearest[stop] = new
    return edges


def preorder(edges):
    """Visit each stop before the stops below it in the tree."""
    children = {0: []}
    for parent, child, _ in edges:
        children[parent].append(child)
        children[child] = []
    order, stack = [], [0]
    while stack:
        stop = stack.pop()
        order.append(stop)
        stack.extend(reversed(children[stop]))
    return order


def approx_tour(d):
    """Metric TSP tour of length at most twice the optimum."""
    return preorder(prim_mst(d))


def tree_length(edges):
    return sum(metres for _, _, metres in edges)


def tour_length(d, tour):
    """Length of the closed tour, including the walk back to the start."""
    return sum(d[a][b] for a, b in zip(tour, tour[1:] + tour[:1]))


def brute_force(d):
    """Shortest tour, found by trying every order of the stops: (n - 1)! orders."""
    best = None
    for order in permutations(range(1, len(d))):
        tour = [0, *order]
        length = tour_length(d, tour)
        if best is None or length < best_length:
            best, best_length = tour, length
    return best


def look_up(word, places, problem):
    place = places.get(word.strip().lower())
    if place is None:
        raise ValueError(f"{problem} '{word.strip()}'. Choose from: {', '.join(sorted(places))}")
    return place


def shops_for(items, browse):
    """Turn a shopping list into the stops to visit, without repeats."""
    sold_at = {item: name for name, shop in SHOPS.items() for item in shop.items}
    names = {name.lower(): name for name in SHOPS if name != ENTRANCE}
    shops = [look_up(word, sold_at, "No shop sells") for word in items]
    shops += [look_up(word, names, "No shop is called") for word in browse]
    if not shops:
        raise ValueError("The shopping list is empty, so there is nowhere to go.")
    return list(dict.fromkeys([ENTRANCE] + shops))


def split_list(text):
    return [part for part in text.split(",") if part.strip()]


def ask_for_stops():
    """Ask for a shopping list, again after a typing mistake."""
    for name, shop in SHOPS.items():
        if name != ENTRANCE:
            print(f"  {shop.unit:7} {name:17} {', '.join(shop.items)}")
    while True:
        items = split_list(input("\nItems to buy (separate with commas): "))
        browse = split_list(input("Shops to window shop at (or press Enter): "))
        try:
            return shops_for(items, browse)
        except ValueError as problem:
            print(f"\n{problem}\nPlease type the list again.")


def draw_route(graph, stops, tour, filename):
    """Draw each level of the mall, straightened out, with the walking route on top."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    NORTH_Y = 30            # LG's south walkway and the single walkways are at y = 0
    BLUE, GREY = "#1f6fcb", "#767676"       # dark enough to read on or beside white

    def position(place):
        level, side, x = SHOPS[place][:3] if place in SHOPS else place
        return level, x, NORTH_Y if (level, side) == ("LG", "north") else 0

    figure, axes = plt.subplots(4, 1, figsize=(9, 8.6), height_ratios=[32, 32, 32, 62])
    axes = dict(zip(LEVELS, axes[::-1]))            # LG at the bottom
    places = {}
    for place in graph:
        level, x, y = position(place)
        places.setdefault((level, y), []).append(x)
    for (level, y), xs in places.items():
        axes[level].plot([min(xs), max(xs)], [y, y], color="#dddddd", lw=9, solid_capstyle="round", zorder=1)
    for north_x, south_x, _ in PASSAGES:
        axes["LG"].plot([north_x, south_x], [NORTH_Y, 0], color="#dddddd", lw=9, zorder=1)
    for level, ax in axes.items():
        for x, side in ESCALATORS:
            ax.scatter([x], [position((level, side, x))[2]], marker="s", s=90, color="#666666", zorder=3)
        ax.set_title(f"Level {level}", loc="left", fontsize=11, fontweight="bold")
        ax.set_xlim(-8, 218)
        ax.set_ylim(-16, 46 if level == "LG" else 16)
        ax.axis("off")

    for a, b in zip(tour, tour[1:] + tour[:1]):
        _, previous = shortest_paths(graph, stops[a])
        place = stops[b]
        while place != stops[a]:
            before = previous[place]
            (level1, x1, y1), (level2, x2, y2) = position(before), position(place)
            if level1 == level2:
                axes[level1].plot([x1, x2], [y1, y2], color=BLUE, lw=2.5, zorder=2)
            place = before

    for shop in SHOPS:
        above = SHOPS[shop].side == "north"
        level, x, walkway_y = position(shop)
        y = walkway_y + (5 if above else -5)
        ax = axes[level]
        ax.plot([x, x], [walkway_y, y], color=GREY, lw=1.5, zorder=1)
        if shop in stops:
            number = tour.index(stops.index(shop))
            ax.scatter([x], [y], s=230, color="#191919" if number == 0 else BLUE,
                       edgecolors="white", linewidths=1.5, zorder=4)
            ax.text(x, y - 0.3, "S" if number == 0 else number, color="white", fontsize=9,
                    fontweight="bold", ha="center", va="center", zorder=5)
        else:
            ax.scatter([x], [y], s=40, color=GREY, zorder=4)
        ax.text(x, y + 4 if above else y - 4, shop, ha="center", va="bottom" if above else "top",
                fontsize=9, color="#191919" if shop in stops else "#666666")
    figure.tight_layout()
    figure.savefig(filename, dpi=200)
    plt.close(figure)


def print_trip(stops, d, edges, routes):
    print("\nStops:")
    for i, stop in enumerate(stops):
        print(f"  {i}  {stop} (level {SHOPS[stop].level})")
    print("\nWalking distances in metres:")
    print("     " + "".join(f"{j:5}" for j in range(len(stops))))
    for i, row in enumerate(d):
        print(f"{i:5}" + "".join(f"{metres:5}" for metres in row))
    print("Triangle inequality holds:", is_metric(d))

    print("\nMinimum spanning tree, in the order Prim's algorithm adds edges:")
    for a, b, metres in edges:
        print(f"  {stops[a]} - {stops[b]}: {metres}")
    print("  Total:", tree_length(edges))

    list_order = tour_length(d, routes["Shopping list order"])
    print(f"\n{'Method':24}{'Metres':>7}{'Minutes':>9}{'Saved':>8}")
    for name, tour in routes.items():
        length = tour_length(d, tour)
        print(f"{name:24}{length:7}{length / WALKING_SPEED:9.1f}{1 - length / list_order:8.0%}")
    if len(stops) > BRUTE_FORCE_LIMIT:
        print(f"Brute force is skipped, because {len(stops)} stops would take too long.")

    print("\nRoutes:")
    for name, tour in routes.items():
        print(f"  {name}:\n    " + " > ".join(stops[i] for i in tour + [0]))


def main():
    parser = argparse.ArgumentParser(description="Plan a short walking route for a mall shopping list.")
    parser.add_argument("--items", type=split_list, default=[], help="items to buy, separated by commas")
    parser.add_argument("--browse", type=split_list, default=[], help="shops to window shop at")
    parser.add_argument("--ask", action="store_true", help="type the shopping list in")
    parser.add_argument("--no-plot", action="store_true", help="do not draw the map")
    args = parser.parse_args()

    if args.ask:
        stops = ask_for_stops()
    elif args.items or args.browse:
        try:
            stops = shops_for(args.items, args.browse)
        except ValueError as problem:
            raise SystemExit(problem)
    else:
        stops = shops_for(EXAMPLE_ITEMS, EXAMPLE_BROWSE)

    graph = build_mall()
    d = distance_matrix(graph, stops)
    edges = prim_mst(d)
    tour = preorder(edges)
    routes = {"Shopping list order": list(range(len(stops))), "MST algorithm": tour}
    if len(stops) <= BRUTE_FORCE_LIMIT:
        routes["Brute force (shortest)"] = brute_force(d)
    print_trip(stops, d, edges, routes)

    if not args.no_plot:
        map_file = Path(__file__).with_name("route.png")
        try:
            draw_route(graph, stops, tour, map_file)
            print(f"\nMap of the MST algorithm's route saved to {map_file}")
        except ImportError:
            print("\nInstall matplotlib to draw the map.")


if __name__ == "__main__":
    main()

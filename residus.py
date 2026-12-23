"""Relaciona les etiquetes d'ImageNet amb els contenidors de reciclatge."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Categoria:
    titol: str
    contenidor: str
    exemples: str
    color_fons: str
    color_text: str
    etiquetes: frozenset[str] = frozenset()


# Cada etiqueta és el primer nom de la classe d'ImageNet. Es comparen senceres:
# buscar "can" dins del text també trobaria "pelican" o "American lobster".
CATEGORIES = {
    "groc": Categoria(
        titol="♻️ Envasos",
        contenidor="Contenidor GROC",
        exemples="Tetrabrics, llaunes, ampolles de plàstic...",
        color_fons="#f2ec33",
        color_text="#000000",
        etiquetes=frozenset({
            "water bottle", "pop bottle", "milk can", "plastic bag", "water jug",
            "lotion", "sunscreen",
        }),
    ),
    "blau": Categoria(
        titol="♻️ Paper i cartró",
        contenidor="Contenidor BLAU",
        exemples="Paper, caixes de cartró, diaris...",
        color_fons="#1f6fb2",
        color_text="#ffffff",
        etiquetes=frozenset({
            "carton", "envelope", "comic book", "menu", "book jacket", "crossword puzzle",
        }),
    ),
    "verd": Categoria(
        titol="♻️ Vidre",
        contenidor="Contenidor VERD",
        exemples="Ampolles i pots de vidre...",
        color_fons="#1d7a3a",
        color_text="#ffffff",
        etiquetes=frozenset({"beer bottle", "wine bottle"}),
    ),
    "marro": Categoria(
        titol="🌱 Orgànic",
        contenidor="Contenidor MARRÓ",
        exemples="Restes de menjar, closques, paper de cuina brut...",
        color_fons="#8b4513",
        color_text="#ffffff",
        etiquetes=frozenset({
            "banana", "pineapple", "jackfruit", "custard apple", "granny smith", "strawberry",
            "orange", "lemon", "fig", "pomegranate", "head cabbage", "broccoli", "cauliflower",
            "zucchini", "spaghetti squash", "acorn squash", "butternut squash", "cucumber",
            "artichoke", "bell pepper", "cardoon", "mushroom", "corn", "pizza", "cheeseburger",
            "hotdog", "burrito", "bagel", "pretzel", "french loaf", "mashed potato", "guacamole",
            "meat loaf", "carbonara", "dough", "paper towel",
        }),
    ),
    "gris": Categoria(
        titol="🚫 Resta",
        contenidor="Contenidor GRIS",
        exemples="Bolquers, tiretes, gots de vidre trencats...",
        color_fons="#5a5a5a",
        color_text="#ffffff",
        etiquetes=frozenset({
            "diaper", "band aid", "toilet tissue", "goblet", "beer glass", "swab",
        }),
    ),
    "desconegut": Categoria(
        titol="🤔 No ho tinc clar",
        contenidor="Cap contenidor assignat",
        exemples="Prova amb una foto més propera i un sol objecte.",
        color_fons="#e6e6e6",
        color_text="#000000",
    ),
}


def nom_principal(etiqueta: str) -> str:
    """'pop bottle, soda bottle' -> 'pop bottle'"""
    return etiqueta.split(",")[0].strip().lower()


def classificar_etiqueta(etiqueta: str) -> str:
    """Retorna la clau de la categoria, o 'desconegut' si l'objecte no és a la llista."""
    nom = nom_principal(etiqueta)
    for clau, categoria in CATEGORIES.items():
        if nom in categoria.etiquetes:
            return clau
    return "desconegut"


def confianca_per_contenidor(prediccions: list[tuple[str, float]]) -> dict[str, float]:
    """Suma la confiança de les prediccions que van al mateix contenidor."""
    totals: dict[str, float] = {}
    for etiqueta, puntuacio in prediccions:
        contenidor = CATEGORIES[classificar_etiqueta(etiqueta)].contenidor
        totals[contenidor] = totals.get(contenidor, 0.0) + puntuacio
    return totals

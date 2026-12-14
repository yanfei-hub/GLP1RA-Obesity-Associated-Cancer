"""Index medication labelling. Never export verbatim free text."""

import re

BRANDS = {
    "semaglutide": ["Wegovy", "Ozempic", "Rybelsus"],
    "tirzepatide": ["Zepbound", "Mounjaro"],
    "liraglutide": ["Saxenda", "Victoza", "Xultophy"],
    "dulaglutide": ["Trulicity"],
    "exenatide": ["Byetta", "Bydureon"],
    "lixisenatide": ["Adlyxin", "Soliqua"],
    "albiglutide": ["Tanzeum"],
    "phentermine": ["Adipex", "Lomaira", "Suprenza", "Ionamin"],
    "phentermine_topiramate": ["Qsymia"],
    "naltrexone_bupropion": ["Contrave"],
    "orlistat": ["Xenical", "Alli"],
}

GLP = list(BRANDS)[:7]

AOM = list(BRANDS)[7:]

BRAND_PATTERNS = {
    mol: [(re.compile(r"\b" + brand + r"\b", re.IGNORECASE), brand) for brand in brands]
    for mol, brands in BRANDS.items()
}

GENERIC = "Ingredient name only"

INSULINS = {"liraglutide": "degludec", "lixisenatide": "glargine"}


def product(subclass, raw_name):
    name = " ".join(str(raw_name).lower().split())
    matches = [brand for rx, brand in BRAND_PATTERNS[subclass] if rx.search(name)]
    if len(matches) == 1:
        return matches[0]
    if not name:
        return "Missing index product name"
    insulin = INSULINS.get(subclass)
    if insulin and "insulin" in name and insulin in name and subclass in name:
        return f"Insulin {insulin}/{subclass}, ingredient names only"
    ingredients = subclass.split("_")
    if (
        not matches
        and all(re.search(r"\b" + x + r"\b", name) for x in ingredients)
        and any(name.startswith(x) for x in ingredients)
        and not re.search(r"\b(insulin|compound(?:ed|ing)?|cyanocobalamin|pyridoxine)\b", name)
    ):
        return GENERIC
    # Keep unexpected product descriptions separate so they can be reviewed.
    return "Other recorded product"


DIABETES_FIELDS = (
    "BaselineType1Diabetes",
    "BaselineInsulin",
    "BaselineSulfonylurea",
    "BaselineDPP4Inhibitor",
    "BaselineSGLT2Inhibitor",
)

COMBOS = {
    "QSYMIA": "phentermine_topiramate",
    "CONTRAVE": "naltrexone_bupropion",
}

STRICT_BRANDS = {
    "WEGOVY": "semaglutide",
    "SAXENDA": "liraglutide",
    "ZEPBOUND": "tirzepatide",
}

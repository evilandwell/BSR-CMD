"""Public category definitions, not per-image ground truth.

CIFAR-20 uses the published CIFAR-100 fine-to-coarse hierarchy. Category
names are a disclosed semantic prior; they are NOT discovered clusters.
"""
CIFAR20_MEMBERS = {
    "aquatic mammals": ("beaver", "dolphin", "otter", "seal", "whale"),
    "fish": ("aquarium fish", "flatfish", "ray", "shark", "trout"),
    "flowers": ("orchid", "poppy", "rose", "sunflower", "tulip"),
    "food containers": ("bottle", "bowl", "can", "cup", "plate"),
    "fruit and vegetables": ("apple", "mushroom", "orange", "pear", "sweet pepper"),
    "household electrical devices": ("clock", "computer keyboard", "lamp", "telephone", "television"),
    "household furniture": ("bed", "chair", "couch", "table", "wardrobe"),
    "insects": ("bee", "beetle", "butterfly", "caterpillar", "cockroach"),
    "large carnivores": ("bear", "leopard", "lion", "tiger", "wolf"),
    "large man-made outdoor things": ("bridge", "castle", "house", "road", "skyscraper"),
    "large natural outdoor scenes": ("cloud", "forest", "mountain", "plain", "sea"),
    "large omnivores and herbivores": ("camel", "cattle", "chimpanzee", "elephant", "kangaroo"),
    "medium-sized mammals": ("fox", "porcupine", "possum", "raccoon", "skunk"),
    "non-insect invertebrates": ("crab", "lobster", "snail", "spider", "worm"),
    "people": ("baby", "boy", "girl", "man", "woman"),
    "reptiles": ("crocodile", "dinosaur", "lizard", "snake", "turtle"),
    "small mammals": ("hamster", "mouse", "rabbit", "shrew", "squirrel"),
    "trees": ("maple tree", "oak tree", "palm tree", "pine tree", "willow tree"),
    "vehicles 1": ("bicycle", "bus", "motorcycle", "pickup truck", "train"),
    "vehicles 2": ("lawn mower", "rocket", "streetcar", "tank", "tractor"),
}

# Common equivalents, kept conservative: ambiguous nouns remain unknown.
CIFAR20_EXTRA = {
    "aquatic mammals": ("aquatic mammal",),
    "flowers": ("flower",), "food containers": ("food container",),
    "household electrical devices": ("household electrical device", "keyboard", "tv"),
    "household furniture": ("sofa",), "insects": ("insect",),
    "large carnivores": ("large carnivore",),
    "large omnivores and herbivores": ("large omnivore and herbivore", "cow", "bull"),
    "medium-sized mammals": ("medium-sized mammal", "opossum"),
    "non-insect invertebrates": ("non-insect invertebrate",),
    "people": ("person", "human",), "reptiles": ("reptile",),
    "small mammals": ("small mammal",), "trees": ("tree",),
}

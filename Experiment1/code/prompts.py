# CLIP 论文使用的 80 个 ImageNet 提示模板
TEMPLATES_80 = [
    "a bad photo of a {}.", "a photo of many {}.", "a sculpture of a {}.", "a photo of the hard to see {}.",
    "a low resolution photo of the {}.", "a rendering of a {}.", "graffiti of a {}.", "a bad photo of the {}.",
    "a cropped photo of the {}.", "a tattoo of a {}.", "the embroidered {}.", "a photo of a hard to see {}.",
    "a bright photo of a {}.", "a photo of a clean {}.", "a photo of a dirty {}.", "a dark photo of the {}.",
    "a drawing of a {}.", "a photo of my {}.", "the plastic {}.", "a photo of the cool {}.",
    "a close-up photo of a {}.", "a black and white photo of the {}.", "a painting of the {}.", "a painting of a {}.",
    "a pixelated photo of the {}.", "a sculpture of the {}.", "a bright photo of the {}.", "a cropped photo of a {}.",
    "a plastic {}.", "a photo of the dirty {}.", "a jpeg corrupted photo of a {}.", "a blurry photo of the {}.",
    "a photo of the {}.", "a good photo of the {}.", "a rendering of the {}.", "a {} in a video game.",
    "a photo of one {}.", "a doodle of a {}.", "a close-up photo of the {}.", "a photo of a {}.",
    "the origami {}.", "the {} in a video game.", "a sketch of a {}.", "a doodle of the {}.",
    "a origami {}.", "a low resolution photo of a {}.", "the toy {}.", "a rendition of the {}.",
    "a photo of the clean {}.", "a photo of a large {}.", "a rendition of a {}.", "a photo of a nice {}.",
    "a photo of a weird {}.", "a blurry photo of a {}.", "a cartoon {}.", "art of a {}.",
    "a sketch of the {}.", "a embroidered {}.", "a pixelated photo of a {}.", "itap of the {}.",
    "a jpeg corrupted photo of the {}.", "a good photo of a {}.", "a plushie {}.", "a photo of the nice {}.",
    "a photo of the small {}.", "a photo of the weird {}.", "the cartoon {}.", "art of the {}.",
    "a drawing of the {}.", "a photo of the large {}.", "a black and white photo of a {}.", "the plushie {}.",
    "a dark photo of a {}.", "itap of a {}.", "graffiti of the {}.", "a toy {}.",
    "itap of my {}.", "a photo of a cool {}.", "a photo of a small {}.", "a tattoo of the {}.",
]

# 手动消歧词表：去掉拉丁学名，消解容易混淆的多义词（如 organ -> pipe organ）
CLEAN_NAMES = {
    "Angora, Angora rabbit": ["Angora rabbit"],
    "English springer, English springer spaniel": ["English springer spaniel"],
    "European fire salamander, Salamandra salamandra": ["European fire salamander", "fire salamander"],
    "Madagascar cat, ring-tailed lemur, Lemur catta": ["ring-tailed lemur"],
    "Newfoundland, Newfoundland dog": ["Newfoundland dog"],
    "Old English sheepdog, bobtail": ["Old English sheepdog"],
    "amphibian, amphibious vehicle": ["amphibious vehicle"],
    "black and gold garden spider, Argiope aurantia": ["black and gold garden spider", "garden spider"],
    "black widow, Latrodectus mactans": ["black widow spider"],
    "bolete": ["bolete mushroom"],
    "breastplate, aegis, egis": ["breastplate"],
    "chain": ["metal chain"],
    "chiton, coat-of-mail shell, sea cradle, polyplacophore": ["chiton", "coat-of-mail shell"],
    "chow, chow chow": ["chow chow dog"],
    "cliff, drop, drop-off": ["cliff"],
    "clumber, clumber spaniel": ["clumber spaniel"],
    "crate": ["wooden crate"],
    "diaper, nappy, napkin": ["diaper", "nappy"],
    "feather boa, boa": ["feather boa"],
    "harvestman, daddy longlegs, Phalangium opilio": ["harvestman", "daddy longlegs"],
    "horned viper, cerastes, sand viper, horned asp, Cerastes cornutus": ["horned viper", "sand viper"],
    "jackfruit, jak, jack": ["jackfruit"],
    "microphone, mike": ["microphone"],
    "notebook, notebook computer": ["notebook computer", "laptop"],
    "organ, pipe organ": ["pipe organ"],
    "patas, hussar monkey, Erythrocebus patas": ["patas monkey", "hussar monkey"],
    "pickup, pickup truck": ["pickup truck"],
    "sax, saxophone": ["saxophone"],
    "scale, weighing machine": ["weighing scale", "weighing machine"],
    "siamang, Hylobates syndactylus, Symphalangus syndactylus": ["siamang", "siamang gibbon"],
    "swing": ["playground swing"],
    "switch, electric switch, electrical switch": ["electric switch", "light switch"],
    "television, television system": ["television"],
    "wallet, billfold, notecase, pocketbook": ["wallet", "billfold"],
    "water buffalo, water ox, Asiatic buffalo, Bubalus bubalis": ["water buffalo", "water ox", "Asiatic buffalo"],
}


def build_prompts(raw_label, mode):
    parts = [s.strip() for s in raw_label.split(",")]
    if mode == "raw_single":
        return [f"a photo of a {raw_label}."]
    if mode == "first_single":
        return [f"a photo of a {parts[0]}."]
    if mode == "syn_single":
        return [f"a photo of a {p}." for p in parts]
    if mode == "syn_t80":
        return [t.format(p) for p in parts for t in TEMPLATES_80]
    if mode == "clean_t80":
        names = CLEAN_NAMES.get(raw_label, parts)
        return [t.format(n) for n in names for t in TEMPLATES_80]
    raise ValueError(f"unknown prompt mode: {mode}")

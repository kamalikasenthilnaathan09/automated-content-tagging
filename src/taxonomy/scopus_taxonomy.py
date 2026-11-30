"""Official Scopus Top-Level Subject Area taxonomy and ASJC code mapping.

This module provides standard dictionaries and utility functions for the 27
top-level subject areas defined by Elsevier / Scopus in the All Science
Journal Classification (ASJC) scheme.

It formalizes the approved 20-category classification label space selected
for the Persevex AI/ML Automated Content Tagging benchmark.
"""

from __future__ import annotations

from typing import Any

# All 27 Scopus Top-Level Subject Areas
SCOPUS_SUBJECT_AREAS: dict[str, dict[str, Any]] = {
    "AGRI": {
        "code": "AGRI",
        "name": "Agricultural and Biological Sciences",
        "description": "Agronomy, animal science, aquatic science, ecology, forestry, horticulture, and plant science.",
        "asjc_range": (1100, 1111),
    },
    "ARTS": {
        "code": "ARTS",
        "name": "Arts and Humanities",
        "description": "History, language, literature, philosophy, visual arts, performing arts, and cultural studies.",
        "asjc_range": (1200, 1213),
    },
    "BIOC": {
        "code": "BIOC",
        "name": "Biochemistry, Genetics and Molecular Biology",
        "description": "Biochemistry, biophysics, biotechnology, cancer research, cell biology, genetics, and molecular biology.",
        "asjc_range": (1300, 1313),
    },
    "BUSI": {
        "code": "BUSI",
        "name": "Business, Management and Accounting",
        "description": "Business, international management, management information systems, marketing, strategy, and accounting.",
        "asjc_range": (1400, 1410),
    },
    "CENG": {
        "code": "CENG",
        "name": "Chemical Engineering",
        "description": "Catalysis, chemical engineering, filtration and separation, fluid flow, and process chemistry.",
        "asjc_range": (1500, 1508),
    },
    "CHEM": {
        "code": "CHEM",
        "name": "Chemistry",
        "description": "Analytical chemistry, electrochemistry, inorganic chemistry, organic chemistry, physical and theoretical chemistry.",
        "asjc_range": (1600, 1607),
    },
    "COMP": {
        "code": "COMP",
        "name": "Computer Science",
        "description": "Artificial intelligence, computational theory, computer networks, graphics, hardware, software, and information systems.",
        "asjc_range": (1700, 1712),
    },
    "DECI": {
        "code": "DECI",
        "name": "Decision Sciences",
        "description": "Information systems and management, management science, operations research, statistics, and probability.",
        "asjc_range": (1800, 1804),
    },
    "DENT": {
        "code": "DENT",
        "name": "Dentistry",
        "description": "Dental hygiene, oral surgery, orthodontics, periodontics, and general dentistry.",
        "asjc_range": (1900, 1903),
    },
    "EART": {
        "code": "EART",
        "name": "Earth and Planetary Sciences",
        "description": "Atmospheric science, geology, geophysics, oceanography, paleontology, and planetary science.",
        "asjc_range": (2000, 2003),
    },
    "ECON": {
        "code": "ECON",
        "name": "Economics, Econometrics and Finance",
        "description": "Economics, econometrics, finance, banking, macroeconomic policy, and behavioral economics.",
        "asjc_range": (2100, 2105),
    },
    "ENER": {
        "code": "ENER",
        "name": "Energy",
        "description": "Energy engineering, fuel technology, nuclear energy, renewable energy, solar energy, and wind power.",
        "asjc_range": (2100, 2105),
    },
    "ENGI": {
        "code": "ENGI",
        "name": "Engineering",
        "description": "Aerospace, biomedical engineering, civil, electrical, mechanical, and industrial engineering.",
        "asjc_range": (2200, 2216),
    },
    "ENVI": {
        "code": "ENVI",
        "name": "Environmental Science",
        "description": "Ecological modeling, environmental chemistry, remediation, pollution, ecology, and water science.",
        "asjc_range": (2300, 2312),
    },
    "HEAL": {
        "code": "HEAL",
        "name": "Health Professions",
        "description": "Physical therapy, occupational therapy, medical imaging, radiography, and rehabilitation.",
        "asjc_range": (3600, 3616),
    },
    "IMMU": {
        "code": "IMMU",
        "name": "Immunology and Microbiology",
        "description": "Applied microbiology, bacteriology, immunology, parasitology, virology, and host defense.",
        "asjc_range": (2400, 2406),
    },
    "MATE": {
        "code": "MATE",
        "name": "Materials Science",
        "description": "Biomaterials, ceramics, composites, electronic materials, metals, polymers, and nanostructured materials.",
        "asjc_range": (2500, 2508),
    },
    "MATH": {
        "code": "MATH",
        "name": "Mathematics",
        "description": "Applied mathematics, discrete mathematics, geometry, analysis, statistics, and theoretical computer science.",
        "asjc_range": (2600, 2614),
    },
    "MEDI": {
        "code": "MEDI",
        "name": "Medicine",
        "description": "Anatomy, cardiology, dermatology, oncology, epidemiology, pathology, pediatrics, and surgery.",
        "asjc_range": (2700, 2748),
    },
    "MULT": {
        "code": "MULT",
        "name": "Multidisciplinary",
        "description": "Cross-disciplinary publications spanning multiple distinct scientific domains.",
        "asjc_range": (1000, 1000),
    },
    "NEUR": {
        "code": "NEUR",
        "name": "Neuroscience",
        "description": "Behavioral neuroscience, cellular neuroscience, cognitive neuroscience, neurology, and sensory systems.",
        "asjc_range": (2800, 2809),
    },
    "NURS": {
        "code": "NURS",
        "name": "Nursing",
        "description": "Advanced practice nursing, care management, community health, clinical nursing, and palliative care.",
        "asjc_range": (2900, 2923),
    },
    "PHAR": {
        "code": "PHAR",
        "name": "Pharmacology, Toxicology and Pharmaceutics",
        "description": "Drug discovery, pharmaceutical science, pharmacokinetics, and toxicology.",
        "asjc_range": (3000, 3005),
    },
    "PHYS": {
        "code": "PHYS",
        "name": "Physics and Astronomy",
        "description": "Acoustics, astronomy, atomic physics, condensed matter, nuclear physics, optics, and statistical physics.",
        "asjc_range": (3100, 3110),
    },
    "PSYC": {
        "code": "PSYC",
        "name": "Psychology",
        "description": "Applied psychology, clinical psychology, developmental psychology, experimental psychology, and neuropsychology.",
        "asjc_range": (3200, 3208),
    },
    "SOCI": {
        "code": "SOCI",
        "name": "Social Sciences",
        "description": "Anthropology, communication, education, geography, law, political science, sociology, and urban studies.",
        "asjc_range": (3300, 3323),
    },
    "VETE": {
        "code": "VETE",
        "name": "Veterinary",
        "description": "Veterinary medicine, animal pathology, companion animals, and veterinary epidemiology.",
        "asjc_range": (3400, 3404),
    },
}

# The 20 approved Scopus categories ordered by frequency in the 2,000-article corpus
APPROVED_20_SCOPUS_CATEGORIES: list[str] = [
    "BIOC",  # 399 articles (19.95%)
    "MEDI",  # 344 articles (17.20%)
    "ENVI",  # 316 articles (15.80%)
    "ENGI",  # 246 articles (12.30%)
    "AGRI",  # 233 articles (11.65%)
    "NEUR",  # 204 articles (10.20%)
    "SOCI",  # 185 articles ( 9.25%)
    "MATE",  # 170 articles ( 8.50%)
    "MULT",  # 167 articles ( 8.35%)
    "IMMU",  # 164 articles ( 8.20%)
    "ENER",  # 130 articles ( 6.50%)
    "PHAR",  # 127 articles ( 6.35%)
    "CHEM",  # 126 articles ( 6.30%)
    "EART",  # 125 articles ( 6.25%)
    "PHYS",  # 113 articles ( 5.65%)
    "COMP",  #  95 articles ( 4.75%)
    "PSYC",  #  90 articles ( 4.50%)
    "CENG",  #  82 articles ( 4.10%)
    "ECON",  #  57 articles ( 2.85%)
    "ARTS",  #  50 articles ( 2.50%)
]

# The 7 excluded Scopus categories (insufficient support < 50 articles)
EXCLUDED_7_SCOPUS_CATEGORIES: list[str] = [
    "VETE",  # 48 articles (2.40%)
    "BUSI",  # 45 articles (2.25%)
    "MATH",  # 33 articles (1.65%)
    "HEAL",  # 30 articles (1.50%)
    "DECI",  # 18 articles (0.90%)
    "NURS",  #  9 articles (0.45%)
    "DENT",  #  2 articles (0.10%)
]

# Curated keyword aliases and technical descriptors for the 20 approved categories
SCOPUS_20_ALIASES: dict[str, list[str]] = {
    "BIOC": [
        "biochemistry", "molecular biology", "genetics", "cell biology", "biomarker",
        "biomarkers", "apoptosis", "mitochondria", "dna", "rna", "rna-seq",
        "transcriptome", "gene expression", "pcr", "genomics", "proteomics",
        "cytotoxicity", "western blotting", "cloning", "crispr", "enzyme", "enzymes",
        "protein", "proteins", "polymorphism", "mutation", "mutations", "metabolism",
        "signal transduction", "cellular", "autophagy"
    ],
    "MEDI": [
        "medicine", "clinical", "patient", "patients", "disease", "diseases",
        "cancer", "tumor", "tumour", "carcinoma", "oncology", "chemotherapy",
        "hospital", "treatment", "therapy", "therapies", "pathology", "surgery",
        "surgical", "biopsy", "diagnosis", "diagnostic", "diagnostics", "cardiovascular",
        "atherosclerosis", "diabetes", "obesity", "hypertension", "asthma", "prostate cancer",
        "breast cancer", "colorectal cancer", "pediatrics", "survival rate"
    ],
    "ENVI": [
        "environmental science", "environment", "environmental", "sustainability",
        "climate change", "ecology", "ecological", "pollution", "air pollution",
        "wastewater", "anaerobic digestion", "circular economy", "life cycle assessment",
        "ecosystem", "ecosystem services", "biodiversity", "conservation", "water quality",
        "carbon", "carbon footprint", "remediation", "waste management", "greenhouse gas",
        "environmental impact", "effluent", "heavy metals"
    ],
    "ENGI": [
        "engineering", "mechanical", "electrical", "civil engineering", "structural",
        "additive manufacturing", "manufacturing", "sensor", "sensors", "finite element",
        "finite element analysis", "aerospace", "robotics", "automation", "actuator",
        "signal processing", "control system", "control systems", "load capacity",
        "strain", "tensile", "vibration", "fatigue", "turbomachinery"
    ],
    "AGRI": [
        "agricultural and biological sciences", "agriculture", "agricultural", "agronomy",
        "aquaculture", "fish", "fisheries", "crop", "crops", "farming", "plant",
        "plants", "livestock", "soil", "soil science", "food security", "cultivar",
        "harvest", "irrigation", "feed", "fertilizer", "pest", "pesticide",
        "horticulture", "grain", "wheat", "rice", "yield"
    ],
    "NEUR": [
        "neuroscience", "brain", "neural", "neuron", "neurons", "fmri", "functional mri",
        "eeg", "mri", "electroencephalography", "hippocampus", "cortex", "cortical",
        "prefrontal cortex", "synaptic", "electrophysiology", "neuroimaging", "resting state",
        "action potential", "alzheimer's disease", "parkinson's disease", "dementia",
        "frontotemporal dementia", "neurodegeneration", "axon", "white matter", "grey matter"
    ],
    "SOCI": [
        "social sciences", "sociology", "social policy", "policy", "governance",
        "education", "educational", "school", "schools", "students", "teachers",
        "gender", "women", "poverty", "inequality", "community", "citizenship",
        "public administration", "social work", "demographic", "urban studies",
        "human rights", "social justice", "ethnography"
    ],
    "MATE": [
        "materials science", "materials engineering", "microstructure", "mechanical properties",
        "thermal conductivity", "x-ray diffraction", "residual stress", "graphene",
        "composite", "composites", "nanoparticles", "nanomaterials", "biomaterials",
        "alloy", "alloys", "thin film", "thin films", "polymer", "polymers",
        "ceramics", "corrosion", "tensile strength", "hardness", "crystallography"
    ],
    "MULT": [
        "multidisciplinary", "interdisciplinary", "cross-disciplinary", "broad scope",
        "general science", "convergent science", "integrated approaches", "complex systems",
        "multi-faceted", "holistic analysis", "multi-domain"
    ],
    "IMMU": [
        "immunology and microbiology", "immunology", "microbiology", "inflammation",
        "immunity", "immune", "immune response", "vaccine", "vaccines", "vaccination",
        "antibodies", "antibody", "antigen", "antigens", "macrophages", "cytokines",
        "immunotherapy", "immunogenicity", "t cells", "b cells", "virus", "viruses",
        "influenza", "bacteria", "bacterial", "antibacterial", "pathogen", "pathogens",
        "infection", "infectious", "biofilm", "antimicrobial resistance"
    ],
    "ENER": [
        "energy", "energy efficiency", "energy storage", "renewable energy",
        "photovoltaic", "photovoltaics", "solar cell", "solar cells", "battery",
        "batteries", "lithium-ion", "wind power", "fuel cell", "fuel cells",
        "power grid", "electricity", "biomass", "biofuel", "thermoelectric",
        "clean energy", "combustion", "power generation"
    ],
    "PHAR": [
        "pharmacology, toxicology and pharmaceutics", "pharmacology", "toxicology",
        "pharmaceutical", "pharmaceuticals", "pharmacy", "drug", "drugs", "drug discovery",
        "pharmacokinetics", "pharmacodynamics", "bioavailability", "dosage", "formulation",
        "toxicity", "toxic", "receptor", "receptors", "inhibitor", "inhibitors",
        "therapeutic agent", "adverse effects", "dose-dependent"
    ],
    "CHEM": [
        "chemistry", "chemical", "organic chemistry", "inorganic chemistry",
        "synthesis", "catalysis", "catalyst", "catalysts", "ligand", "ligands",
        "spectroscopy", "spectroscopic", "mass spectrometry", "nmr", "adsorption",
        "reaction mechanism", "chromatography", "organometallic", "electrochemistry",
        "photocatalysis", "chemical bond", "reagent"
    ],
    "EART": [
        "earth and planetary sciences", "earth sciences", "geology", "geological",
        "geophysics", "geophysical", "oceanography", "ocean", "marine", "atmospheric",
        "meteorology", "hydrology", "seismic", "earthquake", "mineral", "minerals",
        "sediment", "sediments", "paleontology", "stratigraphy", "tectonic", "mantle", "crust"
    ],
    "PHYS": [
        "physics and astronomy", "physics", "astronomy", "quantum", "optics",
        "optical", "laser", "photoluminescence", "photon", "photons", "semiconductor",
        "semiconductors", "magnetic", "magnetism", "astrophysics", "cosmology",
        "electromagnetic", "thermodynamics", "condensed matter", "plasma", "diffraction",
        "relativity", "particle physics"
    ],
    "COMP": [
        "computer science", "computing", "software", "algorithm", "algorithms",
        "machine learning", "deep learning", "artificial intelligence", "neural network",
        "neural networks", "convolutional neural network", "data mining", "big data",
        "natural language processing", "information systems", "database", "cybersecurity",
        "computer vision", "cloud computing", "parallel computing", "data analytics"
    ],
    "PSYC": [
        "psychology", "psychological", "behavior", "behaviour", "mental health",
        "depression", "anxiety", "adhd", "stress", "emotion", "emotions",
        "cognition", "cognitive psychology", "memory", "working memory", "attention",
        "decision-making", "psychopathology", "psychotherapy", "personality",
        "addiction", "eye-tracking", "gambling", "well-being"
    ],
    "CENG": [
        "chemical engineering", "process engineering", "reactor", "reactors",
        "distillation", "separation process", "adsorption", "mass transfer",
        "heat transfer", "fluid dynamics", "membrane separation", "bioprocess",
        "crystallization", "fluidization", "scale-up", "process optimization"
    ],
    "ECON": [
        "economics, econometrics and finance", "economics", "economic", "econometrics",
        "finance", "financial", "banking", "monetary", "macroeconomic", "microeconomic",
        "trade", "fiscal policy", "inflation", "gdp", "investment", "capital market",
        "corporate finance", "econometric", "revenue", "cost-benefit"
    ],
    "ARTS": [
        "arts and humanities", "history", "historical", "philosophy", "philosophical",
        "literature", "literary", "language", "linguistics", "linguistic",
        "visual arts", "music", "cultural studies", "ethics", "ethical",
        "archaeology", "religion", "religious", "rhetoric", "aesthetics"
    ],
}


def get_scopus_name(code: str) -> str:
    """Return the official name for a Scopus 4-letter subject code.

    Parameters
    ----------
    code : str
        The 4-letter subject code (e.g., 'BIOC').

    Returns
    -------
    str
        Official subject name, or 'Unknown Subject Area' if unmapped.
    """
    clean_code = str(code).strip().upper()
    info = SCOPUS_SUBJECT_AREAS.get(clean_code)
    return info["name"] if info else "Unknown Subject Area"


def get_all_scopus_codes() -> list[str]:
    """Return the list of all 27 standard Scopus 4-letter codes."""
    return list(SCOPUS_SUBJECT_AREAS.keys())


def get_approved_20_codes() -> list[str]:
    """Return the ordered list of the 20 approved classification target categories."""
    return APPROVED_20_SCOPUS_CATEGORIES.copy()


def is_approved_20_code(code: str) -> bool:
    """Check whether a code is one of the 20 approved target categories."""
    return str(code).strip().upper() in APPROVED_20_SCOPUS_CATEGORIES


def filter_to_approved_20(codes: list[str]) -> list[str]:
    """Filter an input list of subject codes to only the 20 approved target categories.

    Parameters
    ----------
    codes : list[str]
        List of subject area codes.

    Returns
    -------
    list[str]
        Deduplicated list containing only approved codes in standard order.
    """
    clean_set = {str(c).strip().upper() for c in codes}
    return [c for c in APPROVED_20_SCOPUS_CATEGORIES if c in clean_set]


def get_scopus_aliases(code: str) -> list[str]:
    """Return the list of curated keyword aliases for an approved category."""
    clean_code = str(code).strip().upper()
    return SCOPUS_20_ALIASES.get(clean_code, []).copy()


def validate_scopus_code(code: str) -> bool:
    """Check whether a code is a valid Scopus 4-letter subject area."""
    return str(code).strip().upper() in SCOPUS_SUBJECT_AREAS

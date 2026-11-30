"""Curated multi-label keyword taxonomy with alias mappings for content tagging.

This module defines 25 canonical topic tags synthesized from author keywords
and domain concepts observed in the Elsevier OA corpus. It provides:
- Clear canonical definitions.
- Verified author keyword variants.
- Strict alias mapping without semantic confusion.
"""

from __future__ import annotations

from typing import Any

CANONICAL_KEYWORD_TAXONOMY: dict[str, dict[str, Any]] = {
    "neuroscience-brain": {
        "canonical_tag": "neuroscience-brain",
        "name": "Neuroscience & Brain Imaging",
        "definition": "Studies of the nervous system, brain structures, cognitive functions, and neural imaging modalities (fMRI, EEG, MRI).",
        "variants": [
            "fmri", "functional mri", "mri", "eeg", "resting state", "hippocampus", "brain",
            "neuroscience", "cortex", "prefrontal cortex", "neuroimaging", "neural",
            "synaptic plasticity", "electrophysiology", "action potential", "auditory cortex"
        ],
    },
    "machine-learning-ai": {
        "canonical_tag": "machine-learning-ai",
        "name": "Machine Learning & Artificial Intelligence",
        "definition": "Computational algorithms that learn patterns from data, neural networks, and AI architectures.",
        "variants": [
            "machine learning", "deep learning", "artificial intelligence", "convolutional neural network",
            "neural network", "neural networks", "classification", "clustering", "support vector machine",
            "random forest", "supervised learning", "unsupervised learning", "reinforcement learning",
            "feature selection", "natural language processing"
        ],
    },
    "oncology-cancer": {
        "canonical_tag": "oncology-cancer",
        "name": "Oncology & Cancer Biology",
        "definition": "Investigation of neoplasms, tumor biology, carcinogenesis, apoptosis, and antineoplastic interventions.",
        "variants": [
            "cancer", "prostate cancer", "breast cancer", "tumor", "tumour", "apoptosis", "cytotoxicity",
            "metastasis", "chemotherapy", "carcinoma", "glioblastoma", "oncology", "anticancer",
            "melanoma", "colorectal cancer"
        ],
    },
    "immunology-virology": {
        "canonical_tag": "immunology-virology",
        "name": "Immunology & Virology",
        "definition": "Immune responses, host-pathogen interactions, vaccines, antibodies, and viral mechanisms.",
        "variants": [
            "inflammation", "vaccine", "vaccination", "immunity", "immunogenicity", "influenza",
            "macrophages", "cytokines", "immunotherapy", "antibodies", "virus", "infection",
            "innate immunity", "adaptive immunity", "t cells", "b cells", "viral infection"
        ],
    },
    "genomics-genetics": {
        "canonical_tag": "genomics-genetics",
        "name": "Genomics & Molecular Genetics",
        "definition": "DNA and RNA sequencing, gene regulation, genetic variants, transcriptome, and molecular genetics.",
        "variants": [
            "rna-seq", "transcriptome", "gene expression", "pcr", "genetics", "genomics",
            "next generation sequencing", "polymorphism", "mutation", "dna", "crispr",
            "genotyping", "allele", "genome-wide association"
        ],
    },
    "environmental-sustainability": {
        "canonical_tag": "environmental-sustainability",
        "name": "Environmental Science & Sustainability",
        "definition": "Ecological preservation, waste management, circular economy, pollution control, and climate change.",
        "variants": [
            "sustainability", "climate change", "environment", "wastewater", "anaerobic digestion",
            "circular economy", "life cycle assessment", "air pollution", "biomass", "biodiversity",
            "ecosystem services", "waste management", "pollution", "water quality", "carbon footprint"
        ],
    },
    "materials-engineering": {
        "canonical_tag": "materials-engineering",
        "name": "Materials Science & Engineering",
        "definition": "Structure, properties, characterization, and synthesis of solid-state materials and alloys.",
        "variants": [
            "microstructure", "additive manufacturing", "mechanical properties", "thermal conductivity",
            "x-ray diffraction", "residual stress", "graphene", "composite", "thin films",
            "nanoparticles", "biomaterials", "corrosion", "tensile strength", "alloy"
        ],
    },
    "energy-power-systems": {
        "canonical_tag": "energy-power-systems",
        "name": "Energy & Power Systems",
        "definition": "Energy generation, conversion, storage devices, photovoltaics, renewables, and electrical power efficiency.",
        "variants": [
            "energy efficiency", "energy", "photovoltaics", "silicon", "solar cell", "solar cells",
            "battery", "batteries", "renewable energy", "lithium-ion", "fuel cell", "energy storage",
            "power grid", "wind energy"
        ],
    },
    "mental-health-psychiatry": {
        "canonical_tag": "mental-health-psychiatry",
        "name": "Mental Health & Clinical Psychiatry",
        "definition": "Psychological disorders, psychiatric symptoms, clinical therapies, emotional distress, and addiction.",
        "variants": [
            "depression", "anxiety", "stress", "adhd", "mental health", "psychopathology",
            "gambling", "addiction", "bipolar disorder", "schizophrenia", "ptsd", "suicide", "mood disorders"
        ],
    },
    "neurodegeneration-dementia": {
        "canonical_tag": "neurodegeneration-dementia",
        "name": "Neurodegeneration & Dementia",
        "definition": "Progressive loss of neuronal structure or function including Alzheimer's, Parkinson's, and tauopathies.",
        "variants": [
            "alzheimer's disease", "parkinson's disease", "frontotemporal dementia", "neurodegeneration",
            "dementia", "amyloid", "tau", "cognitive impairment", "huntington's disease", "lewy body"
        ],
    },
    "metabolic-cardiovascular-health": {
        "canonical_tag": "metabolic-cardiovascular-health",
        "name": "Metabolic & Cardiovascular Health",
        "definition": "Endocrine disorders, lipid metabolism, heart disease, vascular physiology, and obesity.",
        "variants": [
            "diabetes", "obesity", "atherosclerosis", "insulin resistance", "cardiovascular",
            "hypertension", "metabolic syndrome", "cholesterol", "myocardial infarction", "heart failure"
        ],
    },
    "cognitive-psychology": {
        "canonical_tag": "cognitive-psychology",
        "name": "Cognitive Psychology & Behavior",
        "definition": "Mental processes including perception, attention, working memory, learning, and decision-making.",
        "variants": [
            "attention", "learning", "memory", "working memory", "emotion", "behavior",
            "decision-making", "cognition", "eye-tracking", "executive function", "perception", "reaction time"
        ],
    },
    "public-health-epidemiology": {
        "canonical_tag": "public-health-epidemiology",
        "name": "Public Health & Epidemiology",
        "definition": "Population health patterns, disease prevention, infectious outbreaks, and epidemiological surveillance.",
        "variants": [
            "public health", "epidemiology", "risk assessment", "risk factors", "health",
            "malaria", "tuberculosis", "prevalence", "mortality", "morbidity", "surveillance", "pandemic"
        ],
    },
    "social-policy-governance": {
        "canonical_tag": "social-policy-governance",
        "name": "Social Policy & Governance",
        "definition": "Public policy, government regulation, institutional governance, law, and social welfare systems.",
        "variants": [
            "policy", "governance", "education", "gender", "poverty", "inequality",
            "social policy", "institutions", "law", "citizenship", "public administration"
        ],
    },
    "biomarkers-diagnostics": {
        "canonical_tag": "biomarkers-diagnostics",
        "name": "Biomarkers & Clinical Diagnostics",
        "definition": "Measurable biological indicators for detecting pathology, disease progression, or drug response.",
        "variants": [
            "biomarker", "biomarkers", "diagnostics", "mass spectrometry", "biosensor",
            "sensitivity", "specificity", "assay", "elisa", "early detection"
        ],
    },
    "agriculture-food-science": {
        "canonical_tag": "agriculture-food-science",
        "name": "Agriculture & Food Science",
        "definition": "Crop production, livestock, aquaculture, soil science, and food security systems.",
        "variants": [
            "aquaculture", "agriculture", "food security", "crops", "soil", "livestock",
            "yield", "fermentation", "food processing", "harvesting", "plant growth"
        ],
    },
    "child-adolescent-development": {
        "canonical_tag": "child-adolescent-development",
        "name": "Child & Adolescent Development",
        "definition": "Human growth, pedagogical dynamics, and developmental milestones in children and youths.",
        "variants": [
            "development", "adolescence", "adolescent", "children", "childhood", "infants",
            "pediatrics", "parenting", "youth", "schooling"
        ],
    },
    "microbiology-infectious-disease": {
        "canonical_tag": "microbiology-infectious-disease",
        "name": "Microbiology & Infectious Diseases",
        "definition": "Bacterial, fungal, and parasitic organisms, antibiotic efficacy, and microbial ecosystems.",
        "variants": [
            "bacteria", "antibacterial", "microbiology", "antimicrobial resistance", "pathogen",
            "biofilm", "escherichia coli", "staphylococcus", "fungi", "probiotics"
        ],
    },
    "chemical-synthesis-catalysis": {
        "canonical_tag": "chemical-synthesis-catalysis",
        "name": "Chemical Synthesis & Catalysis",
        "definition": "Chemical reaction engineering, molecular synthesis, organometallics, and catalytic pathways.",
        "variants": [
            "synthesis", "catalysis", "adsorption", "materials chemistry", "spectroscopy",
            "organic synthesis", "ligand", "electrochemistry", "kinetic", "photocatalysis"
        ],
    },
    "computational-simulation": {
        "canonical_tag": "computational-simulation",
        "name": "Computational Modeling & Simulation",
        "definition": "Mathematical modeling, in-silico simulation, finite element analysis, and computational fluid dynamics.",
        "variants": [
            "simulation", "modelling", "optimization", "cfd", "finite element", "finite element method",
            "algorithm", "numerical simulation", "mathematical model", "monte carlo"
        ],
    },
    "data-analytics-big-data": {
        "canonical_tag": "data-analytics-big-data",
        "name": "Data Analytics & Big Data",
        "definition": "Large-scale data management, spatial GIS analytics, predictive telemetry, and informatics.",
        "variants": [
            "big data", "gis", "data analytics", "data mining", "spatial analysis",
            "informatics", "database", "cloud computing", "information retrieval"
        ],
    },
    "cellular-molecular-biology": {
        "canonical_tag": "cellular-molecular-biology",
        "name": "Cellular & Molecular Biology",
        "definition": "Organelles, intracellular pathways, protein interactions, and membrane mechanics.",
        "variants": [
            "mitochondria", "cell biology", "molecular biology", "oxidative stress", "liver",
            "calcium", "proteomics", "autophagy", "endoplasmic reticulum", "homeostasis"
        ],
    },
    "economic-business-systems": {
        "canonical_tag": "economic-business-systems",
        "name": "Economics & Business Systems",
        "definition": "Macro and microeconomics, corporate finance, market innovation, and supply chain logistics.",
        "variants": [
            "innovation", "economics", "finance", "supply chain", "business",
            "investment", "entrepreneurship", "trade", "cost-benefit"
        ],
    },
    "aging-gerontology": {
        "canonical_tag": "aging-gerontology",
        "name": "Aging & Gerontology",
        "definition": "Biological aging, longevity mechanisms, frailty, and health in geriatric populations.",
        "variants": [
            "aging", "longevity", "frailty", "older adults", "geriatrics",
            "cellular senescence", "age-related", "elderly"
        ],
    },
    "research-methodology-evidence": {
        "canonical_tag": "research-methodology-evidence",
        "name": "Research Methodology & Evidence Synthesis",
        "definition": "Systematic review protocols, meta-analyses, questionnaire validation, and survey instruments.",
        "variants": [
            "systematic review", "meta-analysis", "questionnaire", "case report", "longitudinal",
            "survey", "cohort study", "clinical trial", "randomized controlled trial"
        ],
    },
}

# Construct reverse alias map: variant -> canonical_tag
KEYWORD_ALIAS_MAP: dict[str, str] = {}
for _canonical, _data in CANONICAL_KEYWORD_TAXONOMY.items():
    for _v in _data["variants"]:
        KEYWORD_ALIAS_MAP[_v.lower().strip()] = _canonical


def map_keyword_to_canonical(keyword: str) -> str | None:
    """Map a single raw keyword string to its canonical tag, if matched.

    Parameters
    ----------
    keyword : str
        Raw keyword token.

    Returns
    -------
    str | None
        Canonical tag slug, or None if unmapped.
    """
    clean = str(keyword).lower().strip()
    return KEYWORD_ALIAS_MAP.get(clean)


def map_article_keywords(keywords: list[str]) -> list[str]:
    """Map a list of author keywords to unique canonical taxonomy tags.

    Parameters
    ----------
    keywords : list[str]
        List of raw keywords for an article.

    Returns
    -------
    list[str]
        Deduplicated list of canonical tag slugs.
    """
    canonical_tags: set[str] = set()
    for kw in keywords:
        matched = map_keyword_to_canonical(kw)
        if matched:
            canonical_tags.add(matched)
    return sorted(list(canonical_tags))


def get_all_canonical_tags() -> list[str]:
    """Return all 25 canonical tag slugs."""
    return list(CANONICAL_KEYWORD_TAXONOMY.keys())


def get_canonical_definition(tag: str) -> str:
    """Return the definition of a canonical tag."""
    entry = CANONICAL_KEYWORD_TAXONOMY.get(tag)
    return entry["definition"] if entry else "No definition available."

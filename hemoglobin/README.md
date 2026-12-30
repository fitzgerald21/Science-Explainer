# How a Red Blood Cell Builds Its Hemoglobin

A 7-minute narrated 1080p film: blood vessel → marrow → gene → splicing → ribosome → iron → all eight steps of heme synthesis → assembly → feedback → nucleus ejection → oxygen.

**[Watch the film](How%20a%20Red%20Blood%20Cell%20Builds%20Its%20Hemoglobin.mp4)** (compact 90 MB encode; the rebuild below makes the 340 MB full-quality version).

`./make.sh` rebuilds everything (needs `g++`, `ffmpeg`, `python3`; no GPU, a few hours on 4 cores).

| File | What it does |
|---|---|
| `script.py` | Narration, one line per cue. Every visual is timed to these words |
| `engine.cpp`, `gfx.py` | Software renderer: spheres and meshes, soft shadows, ambient occlusion, depth of field, bloom |
| `mol.py`, `assets.py` | Protein Data Bank structures, membranes, cells |
| `sc_*.py` | The scenes |
| `fold.py` | Physics simulation of the globin chains folding |
| `tts.py`, `align.py` | Kokoro-82M narration, and word timings |
| `audio.py` | Original synthesised score and effects |

## What is real, and what is simplified

- Molecules are experimentally measured structures. The credits list each PDB entry.
- In the heme sequence, the same carbon, nitrogen and oxygen atoms are tracked from glycine and succinyl-CoA to their positions in finished heme. Hydrogens are left out, except the six removed in step 7.
- The hemoglobin crowd is spaced about 7 nm apart, which is what 270 million molecules in a 90 fL cell works out to.
- Oxygen binding morphs between the measured deoxy (2DN2) and oxy (2DN1) structures.
- The folding path is a simplified simulation, guided into the crystal structure at the end.
- Stand-ins: DMT1, STEAP3, the HRI kinase, mitoferrin and the proton pump are drawn using related proteins.
- Not to scale: the DNA loop, intron lengths, RNA thickness, spliceosomes, small free molecules, and all timing. Colors are artistic, apart from heme being red.
- Simplified: step 4 is drawn as a chain that closes while its last ring turns over; the real reaction goes through a spiro intermediate.

## Open questions the film flags

- **How heme leaves the mitochondrion.** FLVCR1b was proposed as the exporter ([JCI 2012](https://www.jci.org/articles/view/62422)). Later work found FLVCR1 carries choline and ethanolamine, and saw no heme import or binding ([2024](https://pubmed.ncbi.nlm.nih.gov/38778100/)).
- **Direct endosome to mitochondrion iron transfer** ("kiss and run") is supported but not the only proposed route ([review](https://pmc.ncbi.nlm.nih.gov/articles/PMC5728310)).

## Sources

- Cells per second, hemoglobin per cell: [McGill OSS](https://www.mcgill.ca/oss/article/health/under-microscope-blood). Published estimates range from about 270 to 300 million per cell ([OpenStax](https://openstax.org/books/anatomy-and-physiology/pages/18-3-erythrocytes)).
- Heme pathway and where each step happens: [PMC4628764](https://pmc.ncbi.nlm.nih.gov/articles/PMC4628764), [PMC7140478](https://pmc.ncbi.nlm.nih.gov/articles/PMC7140478)
- Globin gene looping: [PMC3985645](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3985645/)
- Iron uptake: [PMC5728310](https://pmc.ncbi.nlm.nih.gov/articles/PMC5728310), [PMC5037410](https://pmc.ncbi.nlm.nih.gov/articles/PMC5037410)
- AHSP and assembly: [PMC3070166](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3070166/), [PMC4384432](https://pmc.ncbi.nlm.nih.gov/articles/PMC4384432)
- HRI feedback: [PMC6856985](https://pmc.ncbi.nlm.nih.gov/articles/PMC6856985)
- Divisions, enucleation, organelle clearance: [PMC5742207](https://pmc.ncbi.nlm.nih.gov/articles/PMC5742207), [PMC5288342](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5288342/)

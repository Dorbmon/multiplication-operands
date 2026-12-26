# How Language Models Read and Combine the Operands of Multiplication

This archive contains the manuscript, references, tables, vector figures and style files. The main file is `main.tex`. All numerical exhibits are included. Compilation does not require a model checkpoint, Python or a GPU.

## Overleaf

Upload this ZIP as a new project. Select `main.tex` as the main file and pdfLaTeX as the compiler. Let BibTeX and the cross-references finish. The supplement starts with a linked guide.

## Local build

Use TeX Live with pdfLaTeX, BibTeX and the packages in the preamble. Run `latexmk -pdf main.tex`, or use the following commands.

```sh
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

To build a shorter edition after the full build, use Python 3 and run `python scripts/make_reader.py --full . -o reader.pdf`. Its index refers to the supplement in the full paper.

The research archive is distributed separately. It includes the observation files, analysis and inference programs, interactive evidence browser, executable partial calculations and methodological response. The main text and supplement describe which subsets were selected and how each outcome was scored. The ACL style files retain their [upstream notices](https://github.com/acl-org/acl-style-files).

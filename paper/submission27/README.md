# Which Tokens Should a Student Revisit?

Anonymous ICML 2027 review manuscript. The entry point is main.tex. The three figures are editable TikZ drawings. The style, bibliography style, algorithm and header files are unchanged from the official 2027 archive.

## Build

Use a current full TeX Live or MiKTeX installation including the Times fonts, microtype, natbib, booktabs, hyperref, amsmath, amssymb, eso-pic, forloop and TikZ. On Overleaf, upload the zip and choose pdfLaTeX with main.tex as the main document. For a local build run

    pdflatex main.tex
    bibtex main
    pdflatex main.tex
    pdflatex main.tex

The included main.bbl is the compiled bibliography. Keep the review version anonymous. The expected output is ten US Letter pages including two appendix pages. The main text concludes on page seven. The outcome recount is distributed separately.

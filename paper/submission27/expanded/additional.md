## Expanded evidence tables

Use Python 3 and NumPy in the directory containing this README. Run

    python verify.py
    python tables.py

The first script reproduces the central comparisons. The second produces tables.tex for the expanded manuscript. It uses the functions defined in verify.py without running its command-line analysis. Run the scripts separately so their random number streams start from the specified seeds. The final table file contains 41 commands. Copy it to the LaTeX source directory to regenerate the appendix tables. The illustrative arithmetic example, narrative estimates, main tables and figures are separately typeset.

- extended.npz adds archived binary outcomes, stop flags, local evaluation rates and gradient reports. An array suffix of _stops denotes the generation length limit. Within a dataset, outcomes use the same sorted question keys as the primary file. The 18 overlapping policy vectors agree.
- error and random give 32-label span experiments, e4b uses common indices, dir and e11 vary position, e12 adds a regularizer and e13b partitions the predicted horizons. e15 and e16 vary grouping. c021 varies reservation counts. e22 varies the target source and e25 varies the model pair.
- Arrays ending __local are rates of agreement at successful substitutions, unsuccessful substitutions, previously agreeing positions and all probe tokens. They contain summary rates only. fork_redraw contains binary original and substituted grades for the separate two-branch experiment. horizon contains the preview length and two reported AUROCs. prospective contains archived rank correlations and coefficients of determination.
- e24 arrays ending in cos0 through cos3 are the four gradient comparisons in manuscript order. Rows are steps 0, 10, 50, 150 and 167. Columns give global cosine, first and second norm, negative microbatch fraction and 28 layer cosines. c020 logs give updates, training seconds, projection count and mean gradient cosine. The joint baseline lacks a separate cosine and stores NaN there.
- fork_ and prefix_ identify the first and edited continuation experiments. D and E denote correct and incorrect prompts. Final chain digits give depth. suffix_check records the count of rows and disagreements between grading paths. transfer_ identifies the early suite and cont_ the separate mixed-parent continuation. validation.csv contains anonymized run group, validation loss, agreement and accuracy for the exploratory validation analysis.

The two-branch experiment differs from the original archived-failure probe. Do not replace the number of original successful substitutions by the number of correct substituted branches in the second experiment. The supplied outputs permit recounting, not independent reconstruction of raw prompts, checkpoint weights or training jobs.


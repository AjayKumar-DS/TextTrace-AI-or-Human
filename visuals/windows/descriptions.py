"""The text behind each ⓘ button: what you see, how it is calculated, what to try."""

MODEL = ("<b>Model:</b> TF-IDF (word 1–2-grams + character 3–5-grams, 400k features) + logistic regression, "
         "trained on the 192,710 training texts (clean version). Texts are read in 150-word parts.")

# starts almost every "Try it"
KEEP = ("<b>Select:</b> drag over words or points, or click one, and they stay marked in every window (Esc clears). "
        "<b>Keyboard:</b> Tab to a view, then arrow keys, Shift + arrows, Enter.<br>")

DESCRIPTIONS = {
    "words": dict(
        about="The words that push this text most toward <b>human</b> (blue) or <b>AI</b> (orange). Word size (cloud) "
              "or bar length (bars) = how hard the word pushes.",
        calc=["The text is cut into 150-word parts (at most 10). Each part becomes one TF-IDF vector: word 1–2-grams "
              "+ character 3–5-grams, 400k features.",
              "The 5-class logistic regression (human, polish, rewrite, generate, scratch) scores it. For every "
              "feature <i>f</i> in the text, with TF-IDF value <i>x<sub>f</sub></i>: <b>pull<sub>f</sub> = "
              "x<sub>f</sub> · (Σ<sub>k</sub> m<sub>k</sub> w<sub>k,f</sub> − w<sub>human,f</sub>)</b>, where "
              "<i>w</i> are the model's weights and m<sub>k</sub> = P(k) / P(AI) mixes the four AI tasks by their "
              "probability. This is the feature's push on log(P(AI) / P(human)).",
              "A feature's pull is split evenly over the places it occurs; a word pair gives half to each word; a "
              "character n-gram goes to the word it sits in.",
              "The model's starting bias is spread evenly over all words, so the words' pushes add up exactly to the "
              "text's log(P(AI) / P(human)).",
              "Per distinct word (case and edge punctuation ignored) the pushes are summed over the whole text: "
              "&gt; 0 pushes to AI, &lt; 0 to human. Cloud: top 16 per side, the harder the push, the larger the "
              "word (never below a readable size). Bars: top 8 per side on one shared scale."],
        tip=KEEP + "Switch between <b>Word cloud</b> and <b>Tug-of-war</b> (bars) at the top. Hover a word: a card shows its "
            "push and how often it is used, and every place it appears is marked in the text and in the other "
            "windows."),
    "task": dict(
        about="<b>Top:</b> the final probability of each step on the ruler human → polish → rewrite → generate → "
              "scratch. <b>Bottom:</b> the reading trail, one dot per word read; the diamond is where the text ends "
              "up.",
        calc=["The same 5-class logistic regression is run again after every word: on words 1…<i>i</i> (a fresh "
              "TF-IDF vector of that prefix), giving P<sub>i</sub>(k) for the five classes.",
              "The ruler steps are numbered human = 0, polish = 1, rewrite = 2, generate = 3, scratch = 4. A dot sits "
              "at the expected step <b>E<sub>i</sub> = Σ<sub>k</sub> k · P<sub>i</sub>(k)</b>, at height <i>i</i> "
              "(words read), coloured by the class leading after word <i>i</i>.",
              "The bars are the final probabilities. The answer is the most likely of the <b>four AI tasks</b>, so "
              "a text that looks human is still given its closest AI task.",
              "Long texts: after word <i>j</i> of part <i>p</i> the answer is the word-weighted average of the "
              "finished parts' final answers and part <i>p</i> read up to word <i>j</i>."],
        tip=KEEP + "Hover a bar to mark the words where that step was ahead, or a dot to mark its word, in every window. A trail that "
            "drifts right means more and more AI evidence."),
    "hexagon": dict(
        about="Each corner is one AI model. The path shows the answer moving while the text is read; the star is the "
              "final answer.",
        calc=["A second logistic regression on the same TF-IDF features, trained on the <b>AI texts only</b>, gives "
              "six probabilities: gpt_4o, claude, gemini, qwen, llama, deepseek.",
              "It is run again after every word (words 1…<i>i</i>), like the other reading paths.",
              "Corner <i>k</i> sits at V<sub>k</sub> = (cos θ<sub>k</sub>, sin θ<sub>k</sub>) on a unit hexagon. "
              "After word <i>i</i> the dot is at <b>Σ<sub>k</sub> P<sub>i</sub>(k) · V<sub>k</sub></b>: the "
              "probability-weighted average of the corners. Near the centre = undecided, near a corner = sure.",
              "The answer is the model with the highest final probability. The question is only asked for AI "
              "texts, so this view closes when the verdict is human."],
        tip=KEEP + "Press ▶ Play reading and watch the answer travel between the corners; hover a dot to mark its word, "
            "or a corner to mark the words where that model was ahead, in every window."),
    "verdict": dict(
        about="P(human) (blue) and P(AI) (orange) after every word read, stacked to 100%.",
        calc=["The 5-class logistic regression is run again after every word on words 1…<i>i</i>: "
              "<b>P<sub>i</sub>(AI) = 1 − P<sub>i</sub>(human)</b> = the sum of the four AI tasks.",
              "Texts are read in 150-word parts (part 1, part 2 …, at most 10). After word <i>j</i> of part "
              "<i>p</i>: (Σ<sub>finished</sub> n<sub>q</sub> P<sub>q,final</sub> + j · P<sub>p,j</sub>) / "
              "(Σ<sub>finished</sub> n<sub>q</sub> + j), so the last point is the word-weighted average of all "
              "parts.",
              "The dashed lines with arrows mark where the leader changes; a new leader only counts once it stays "
              "ahead for at least 3 words.",
              "<b>The percentage top left</b> (the gauge) is this chart's last point: P(AI) = 1 − P(human) after "
              "the whole text.",
              "<b>The training data is not 50/50.</b> In the 192,710 training texts: scratch 65%, human 30%, "
              "and generate, rewrite and polish about 2% each. The model was trained with <i>class_weight = balanced</i>, so each "
              "of the 5 classes counts equally, as if each were 20%. Human is 1 class of 5, so 50% is not a neutral "
              "middle: a text with weak evidence drifts toward a high P(AI).",
              "<b>The HUMAN / AI label is a different rule:</b> it takes the single most likely of the 5 classes "
              "(AI when that is not human), not P(AI) ≥ 50%. So the gauge can show 57% AI while the label says "
              "human: P(human) = 43% still beats each AI task on its own (the 57% is split over four tasks).",
              "The Confusion Matrix uses a third rule: a test text is called AI when P(AI) ≥ 50%. Its accuracy "
              "therefore describes that rule, not exactly the label shown top left."],
        tip=KEEP + "Hover the chart: the word read at that moment is marked in the text and in every other window. "
            "Watch where the verdict flips."),
    "models": dict(
        about="The six models' shares after every word read, stacked to 100%. The legend gives the final shares.",
        calc=["The six-model logistic regression (trained on AI texts only) is run again after every word on words "
              "1…<i>i</i>; each band is P<sub>i</sub>(model).",
              "Long texts: the 150-word parts are joined by the same word-weighted average as the other reading "
              "paths.",
              "The arrows at the top name the model that takes the lead; a new leader only counts once it stays "
              "ahead for at least 3 words.",
              "Only asked for AI texts, so this view closes when the verdict is human."],
        tip=KEEP + "Hover the chart to see every model's share after that word; the word is marked in every window."),
    "accuracy": dict(
        about="How often this detector is right on texts it never saw in training. Rows = true answer, columns = the "
              "detector's answer; each cell shows its share of the row and the number of texts.",
        calc=["Test set: the 59,039 held-out texts (B-test + SIG), first 150 words of each, scored once by "
              "scripts/make_app_data.py.",
              "<i>AI or human</i>: all test texts; called AI when P(AI) = 1 − P(human) ≥ 0.5. Rows: human, "
              "AI-modified (polish, rewrite), AI-generated (generate, scratch).",
              "<i>Writing task</i>: AI test texts only; the answer is the most likely of the four AI tasks (4 × 4). "
              "<i>Which model</i>: AI test texts only, the six-model regression (6 × 6).",
              "<b>Cell %</b> = texts in the cell / texts in its row. <b>Overall accuracy</b> = correct texts / all "
              "texts (AI or human: human called human, AI rows called AI; otherwise the diagonal).",
              "<b>Right when it says X</b> = precision of the column your text fell in: of the test texts called X, "
              "the share that really are X. The ring marks your text's true row (Random SIG text only)."],
        tip=KEEP + "Switch between the three questions above the matrix. Hover a cell to mark the words where its answer (the "
            "column) was ahead, in every window. "
            "Open <b>Explore the Dataset</b> to fill the matrix with only some of the texts. "
            "Try a Random SIG text: the cell marked “you” is where your text landed."),
    "explore": dict(
        about="Where the detector goes wrong, over all 59,039 test texts. <b>Top:</b> the share of wrong answers per "
              "source. <b>Bottom:</b> the same per year, for the two conferences. The question is the one chosen in the "
              "Confusion Matrix window.",
        calc=["<b>Wrong answers</b> = wrong texts / all texts of that source or year, with the same answers as in the "
              "confusion matrix.",
              "<b>Sources:</b> peer reviews of the conferences ICLR and NeurIPS, Reddit posts, open questions, and the "
              "DIG and SIG parts of the MIRAGE dataset.",
              "<b>Years:</b> only the peer reviews have one (25,567 test texts). It is the year of the conference, also "
              "for the AI versions, so not the year in which the AI wrote them. There is no NeurIPS 2020 in the data.",
              "Small groups jump around by chance: check the number of texts when you hover."],
        tip="Choose a source or a writer, or drag over bars or years (double-click clears). "
            "The Confusion Matrix then shows only those texts. Example: choose <b>human</b> and "
            "compare 2022 with the years before."),
}

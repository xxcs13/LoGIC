REASONING_PROMPT = """Given a question of a long video and potential candidates: 
Question: {query}

Candidates: {candidates}

You need to retrieve the relevant video segments to answer the question. Note that you do not need to see the video. But based on the question please think step by step what are the important things for retrieval.

[keywords] Please identify the information, like entities, scene, action from the question that is important to retrieve the segments for further answer the question. Do not include the candidates in the keywords.

[candidates_necessary] Do you think the information in the candidates is necessary for retrieval? Answer yes or no.

[multiple] Do you think it needs to aggregate the information from multiple segments to answer the question? ONLY answer yes or no.

[time] Please identify if it can tell the question is asking which part of the video. Answer begin, end or none.

[tool] Do you think it needs additional step for answering the question, please select from [object counting, action counting, order, none].

[global] Can this question be answered based on the overall understanding of the whole video? (e.g., “What is the main topic of the video?” or “What is the main content of the video?”)

Please output the final answer in json format, for example:
{{"multiple": "no", "keywords": ["man in black"], "time": "begin", "tool": "none", "candidates_necessary": "yes", "global": "yes"}}
"""

PRED_PROMPT = "Respond with only the letter of the correct option.\n"

# Event decomposition for the ordering operator (--order_vlm_decompose); names no option-formatting convention. Worked examples appear in no evaluation set.
ORDER_DECOMPOSE_PROMPT = """You read a multiple-choice question about a video together with its options,
and report whether it asks for several distinct events to be put into the order in which they happen in
the video, with every option proposing a different order over that same set of events.

When it is such a question, list the events being ordered, then restate each option as the order it
proposes, writing every event out in full and reusing exactly the wording you listed. When it is not,
say so instead.

Work only from the wording in front of you. You know nothing about the video and must not invent events
it might contain: the events and the proposed orders are already written in the question and its options.

Four worked examples follow.

=== Example 1 ===
Question: In what order does the gardener carry out these tasks?
1. Turning the compost heap.
2. Sowing the carrot seeds.
3. Watering the seed trays.
Options:
A. 2, 3, 1
B. 1, 2, 3
C. 3, 1, 2
D. 2, 1, 3
Answer:
{{"is_ordering": true, "events": ["Turning the compost heap", "Sowing the carrot seeds", "Watering the seed trays"], "orderings": {{"A": ["Sowing the carrot seeds", "Watering the seed trays", "Turning the compost heap"], "B": ["Turning the compost heap", "Sowing the carrot seeds", "Watering the seed trays"], "C": ["Watering the seed trays", "Turning the compost heap", "Sowing the carrot seeds"], "D": ["Sowing the carrot seeds", "Turning the compost heap", "Watering the seed trays"]}}}}

=== Example 2 ===
Question: Which option gives the order in which the repairs are carried out?
Options:
A. patching the tyre, then straightening the wheel, then oiling the chain
B. oiling the chain, then patching the tyre, then straightening the wheel
C. straightening the wheel, then oiling the chain, then patching the tyre
D. patching the tyre, then oiling the chain, then straightening the wheel
Answer:
{{"is_ordering": true, "events": ["patching the tyre", "straightening the wheel", "oiling the chain"], "orderings": {{"A": ["patching the tyre", "straightening the wheel", "oiling the chain"], "B": ["oiling the chain", "patching the tyre", "straightening the wheel"], "C": ["straightening the wheel", "oiling the chain", "patching the tyre"], "D": ["patching the tyre", "oiling the chain", "straightening the wheel"]}}}}

=== Example 3 ===
Question: What does the chef do immediately after draining the pasta?
Options:
A. Grates the cheese.
B. Pours in the sauce.
C. Sets the table.
D. Opens a window.
Answer:
{{"is_ordering": false}}

=== Example 4 ===
Question: What is the correct order of the cities the presenter visits?
Options:
A. Lisbon, Porto, Faro
B. Madrid, Seville, Granada
C. Naples, Turin, Bologna
D. Bruges, Ghent, Antwerp
Answer:
{{"is_ordering": false}}

Example 3 is not an ordering question because it asks about one moment rather than a whole order, and
example 4 is not one because the options name four different sets of places rather than rearranging a
single set, so no option can be compared against the others as an order.

Now answer for this question. Respond with JSON and nothing else, in one of these two forms:
{{"is_ordering": true, "events": [...], "orderings": {{"A": [...], "B": [...]}}}}
{{"is_ordering": false}}

=== Your question ===
Question: {question}
Options:
{options}
Answer:
"""

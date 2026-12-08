# Regex order-parser coverage (0-GPU)


## videomme  (total 2700)

- ordering intent: 144 (5.33%)
- parser fires:    89 (3.30%)
- intent but no parse (coverage gap): 55

| branch | rows |
|---|---|
| intent_no_parse | 55 |
| stem_alpha | 52 |
| named_comma | 18 |
| stem_circled | 16 |
| stem_num | 3 |

### coverage-gap questions (intent yes, parse no)

- `What was the next step taken by the operator after filling the bottle with oil?` | opts: ['A. Applied glue to cork.', 'B. Added blue food dye.', 'C. Added 1/3 water.', 'D. Put the cork on the bottle.']
- `What is the correct sequence of events in the formation of rain?` | opts: ['A. Evaporation, condensation and then th', 'B. Condense, evapor and then the raindro', 'C. The raindrop forms, evapors and then ', 'D. The raindrop forms, condenses and the']
- `In what order did the movement occur in the focused image within the video?` | opts: ['A. It moved from the bottom right to the', 'B. It moved from the bottom left to the ', 'C. It moved from the bottom left to the ', 'D. It moved from the top left to the bot']
- `How many steps does the man walk in this video?` | opts: ['A. 2.', 'B. 3.', 'C. 4.', 'D. 5.']
- `Assuming groups are numbered in chronological order of appearance in the video, with the first group being the one that appears first in the video. To` | opts: ['A. Second group.', 'B. First group.', 'C. Third group.', 'D. It cannot be inferred from this video']
- `What is the last step that this video showcases to DIY a keychain using popsicle sticks?` | opts: ['A. Drill a keyring hole on the popsicle ', 'B. Decorate the sticks using colored pen', 'C. Put the keychain through the hole.', 'D. Cut a small piece from the entire sti']
- `What is the second step in the production process?` | opts: ['A. Remove the core.', 'B. Cut off the head.', 'C. Peel off the skin.', 'D. Clean the outer skin.']
- `What's the correct order of the following events?
1. Creating basic background.
2. Add a few flowers to the painting.
3. Building up the texture of th` | opts: ['A. 4, 1, 2, 3.', 'B. 2, 4, 1, 3.', 'C. 1, 4, 2, 3.', 'D. 1, 4, 3, 2.']
- `Suppose Emily purchased some company stock in 2005 at a price of $50 per share. She passed away in 2020, when the stock's market value was $150 per sh` | opts: ['A. $4.5 per share.', 'B. $27 per share.', 'C. $19.5 per share.', 'D. $15 per share.']
- `What is the correct order in which the billionaires appear in the video?` | opts: ['A. Warren Buffett, Morris Pearl, Elon Mu', 'B. Warren Buffett, Jeff Bezos, Elon Musk', 'C. Warren Buffett, Elon Musk, Jeff Bezos', 'D. Morris Pearl, Jeff Bezos, Elon Musk.']
- `What's the order of the following types of weathering in the video?` | opts: ['A. Mechanical weathering, chemical weath', 'B. Biological weathering, chemical weath', 'C. Chemical weathering, biological weath', 'D. Mechanical weathering, biological wea']
- `What's the correct order of these following events?` | opts: ['A. Asia moved southwards, creatures were', 'B. Two continents collided, creatures we', 'C. Australia moved northwards, creatures', 'D. Creatures were seperated by current, ']
- `What did the youtuber advise in order to save Kiribati?` | opts: ['A. Bring tourists there and make them aw', 'B. Build up the sea wall.', 'C. Bring tourists there and attract more', 'D. Buy other islands and ask local peopl']
- `According to the order in the video, what is the fourth GPT introduced (except GPT Finder)?` | opts: ['A. Diagrams.', 'B. Logo Creator.', 'C. Prompt Perfect.', 'D. GPT Finder.']
- `Which step introduced in this video does not require the collaboration of two excavators?` | opts: ['A. Detachment phase of the marble blocks', 'B. Loading the marble blocks into a dump', 'C. Carrying the marble blocks in the nar', 'D. Mining for cutting the marble blocks.']
- `What was the order of countries that finished first for each leg of the relay race in the video?` | opts: ['A. United States, United Kingdom, United', 'B. United States, United Kingdom, United', 'C. United Kingdom, United States, United', 'D. United States, United Kingdom, United']
- `In what order do the 2012 London men's 100m final, the 2018 Beijing men's 100m final, and the 2012 London women's 100m final appear in the video?` | opts: ["A. The 2008 men's 100m final in Beijing ", "B. The 2012 London men's 100m final appe", "C. The 2012 London women's 100m final ap", 'D. Neither.']
- `Among the four matches, in which order do the two athletes consecutively appear back to the Rio2016 board?` | opts: ['A. Zhang-Ma-Zhang-Ma.', 'B. Ma-Ma-Zhang-Zhang.', 'C. Ma-Zhang-Ma-Zhang.', 'D. Zhang-Zhang-Ma-Ma.']
- `Based on the order of introduction in the video, which of the following options is introduced last?` | opts: ['A. Largest mouth gape (female).', 'B. Longest legs.', 'C. Tallest family: 203.29 cm (6 ft 8.03 ', 'D. Largest mouth gape (male).']
- `According to this video, in which order do the following events happen?
(a) Showcasing the work.
(b) Starting from the center.
(c) Mastering curves.
(` | opts: ['A. (a)(b)(c)(d)(e).', 'B. (b)(c)(d)(a)(e).', 'C. (e)(b)(c)(a)(d).', 'D. (c)(d)(b)(a)(d).']
- `According to the video, what is the chronological order in which the following actions occur?
(a) Weaving in the ends.
(b) Crocheting a single crochet` | opts: ['A. (a)(b)(c)(d)(e).', 'B. (e)(b)(c)(a)(d).', 'C. (c)(d)(b)(a)(d).', 'D. (d)(e)(b)(a)(c).']
- `What is the first step to make the handcraft?` | opts: ['A. Cut the threads into pieces by scisso', 'B. Glue the threads.', 'C. Put the threads onto heart paper.', 'D. Iron the threads.']
- `Which of the following options correctly orders the items according to their order in the video?` | opts: ['A. Gin, hand wipes, AirTag.', 'B. EarPods, Sleep Master mask, water bot', 'C. Passport, freckle pen, Earpods.', 'D. Tarot card, lip balm, sponge.']
- `What is the correct order of the countries involved in the video?` | opts: ['A. United States, Italy, France.', 'B. United States, France, United Kingdom', 'C. France, United States, Italy.', 'D. Australia, UK, USA.']
- `What is the correct order in which the characters appear in the video?` | opts: ['A. Dog walkers, motorcycle riders, skate', 'B. The man in the car, the man carrying ', 'C. People with violins, people on motorc', 'D. Motorcycle riders, skateboarders, dog']
- `What is the correct chronological order in which the following looks appeared?` | opts: ['A. Academy Awards, Teen Vogue Young Holl', 'B. Met Gala, Vogue US, Emmy Awards.', "C. Vanity Fair's Women in Hollywood, Dre", 'D. Met Gala, The Greatest Showman, Dune ']
- `Which of the following options has the correct sequence of events sort of appearing in the video?` | opts: ['A. Study in the library, eat lunch, work', 'B. Eat lunch, study in the library, work', 'C. Study in the library, eat lunch, work', 'D. Do interviews, eat lunch, study at th']
- `Which of the following options correctly orders the sequence of the boy's daily itinerary?` | opts: ['A. Go to class, go home, go to study roo', 'B. Attend classes, go to private tutorin', 'C. Go to class, go home, go to private t', 'D. Neither.']
- `Which of the following options correctly sorts the sequence of events in the video?` | opts: ['A. Eating, having a rest, sweeping the f', 'B. Taking a shower, having lunch, studyi', 'C. Working out in the gym, taking a show', 'D. Cleaning up the house, having dinner,']
- `In what order do burpees, jump squats and push-ups appear in the video?` | opts: ['A. First jump squats, then push-ups, the', 'B. First jump squats, then burpees, then', 'C. First burpees, then push-ups, then ju', 'D. First burpees, then jump squats, then']
- `As depicted in the video, in what order does the author present Bernini's four masterpieces created for Borghese in a single scene?` | opts: ['A. "The rape of  Persephone", "Apollo an', 'B. "David", "Aeneas, Anchises, and Ascan', 'C. "Apollo and Daphne", "Aeneas, Anchise', 'D. "Aeneas, Anchises, and Ascanius fleei']
- `What kind of experts does Kmele consult in sequence in the video?` | opts: ['A. Spiritual leaders, neuroscientists, e', 'B. Physicists, neuroscientists, entrepre', 'C. Neuroscientists, spiritual leaders, e', 'D. Entrepreneurs, spiritual leaders, phy']
- `In what order are the following planets introduced in the video?` | opts: ['A. Venus, Jupiter, Neptune.', 'B. Mercury, Jupiter, Mars.', 'C. Venus, Neptune, Jupiter.', 'D. Jupiter, Mercury, Neptune.']
- `What is the order in which the restrictions on the use of weapons under international law are introduced in the video?` | opts: ['A. Chemical weapons and poisons, biologi', 'B. Chemical weapons and poisons, biologi', 'C. Chemical weapons and poisons, biologi', 'D. Chemical weapons and poisons, biologi']
- `Which of the following is the correct order of events in the video?` | opts: ['A. The court receives case materials, de', 'B. The police arrested two suspects, the', 'C. Detectives collect evidence from the ', 'D. Psychology experts testify in court, ']
- `Which of the following options correctly sorts the order in which events appear in the video?` | opts: ['A. Discussion of Are NFT securities, exa', 'B. An introduction to the revolutionary ', 'C. An introduction to what NFT is, examp', 'D. An introduction to what NFT is, examp']
- `In which order are the following steps introduced in this video?
(a) Solving the middle layer.
(b) Matching corner pieces with the center.
(c) Solving` | opts: ['A. (b)(c)(a)(d)(d).', 'B. (d)(a)(c)(b)(e).', 'C. (a)(c)(b)(d)(e).', 'D. (b)(d)(a)(c)(e).']
- `Which of the following steps has the most scenarios during the demonstration according to the video?` | opts: ['A. Solving the White Corners.', 'B. Solving the Corners.', 'C. Solving the Middle Layer.', 'D. Solving the Yellow.']
- `In what sequence are the following topics introduced in this video?
(a) Different types of grills.
(b) Venting.
(c) Lighting considerations.
(d) Cooki` | opts: ['A. (b)(c)(a)(d)(d).', 'B. (d)(a)(c)(b)(e).', 'C. (a)(c)(b)(d)(e).', 'D. (c)(b)(a)(d)(a).']
- `Assuming the order of the matches is arranged in the order of appearance in the video, with the first match being the first one played in the video. W` | opts: ['A. The person who won the championship i', 'B. The person who won the championship i', 'C. The person who won the championship i', 'D. The person who won the championship i']

## mlvu  (total 2174)

- ordering intent: 259 (11.91%)
- parser fires:    259 (11.91%)
- intent but no parse (coverage gap): 0

| branch | rows |
|---|---|
| stem_num | 136 |
| named_arrow | 123 |

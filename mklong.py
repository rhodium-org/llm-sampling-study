"""Long conversations whose last question needs a detail given at the start, with long documents in between.
Writes long.txt (count + token ids) and long.json (the question and the facts a right answer must contain)."""
import json, os, sys; from transformers import AutoTokenizer
D = os.environ.get("LLAMA_CPP", "../llama.cpp") + "/docs/"; tok = AutoTokenizer.from_pretrained("model-15")
def doc(name, a, n): return open(D + name).read()[a:a + n]
C = [
 ("Hi, I'm planning a trip. I'm allergic to peanuts, I'm travelling with my two kids aged 4 and 9, and we land in Lisbon on 14 March.", ["docker.md", "moe-cache.md"], "Back to my trip. Remind me what you know: which city, what date do we land, and what must a restaurant know about me?", ["Lisbon", "14 March", "peanut allergy"]),
 ("For context, my home server is called Falcon. It has 48 GB of RAM, runs Debian 12, and its address ends in .77.", ["multi-gpu.md", "function-calling.md"], "Write me a short note for a colleague describing my home server, with its name, memory and operating system.", ["Falcon", "48 GB", "Debian 12"]),
 ("I run a small bakery. We sell a sourdough loaf for 4.50 pounds and a rye loaf for 5.25 pounds, and we are closed on Mondays.", ["speculative.md"], "Thanks. Now draft a short sign for my bakery window listing the two loaves with prices and the day we are closed.", ["sourdough 4.50", "rye 5.25", "closed Mondays"]),
 ("My dog Biscuit is a six year old beagle who takes 50 mg of carprofen every morning. The vet is Dr Okafor.", ["build.md"], "I'm leaving Biscuit with a sitter. Write the sitter a short message about the medicine, including dose and time, and who the vet is.", ["carprofen 50 mg", "every morning", "Dr Okafor"]),
 ("I'm writing a story. The hero is Mirela, a lighthouse keeper who is afraid of the dark. Her brother Anton drowned in 1962.", ["autoparser.md"], "Let's return to my story. Write an opening paragraph that mentions the hero's job, her fear and what happened to her brother.", ["Mirela", "lighthouse keeper", "afraid of the dark", "Anton drowned"]),
 ("Our team has decided: we release version 3.2 on Friday, Priya signs off the tests, and the database migration must run before the web servers restart.", ["docker.md", "tts-norm-patterns.md"], "Summarise the release plan we agreed at the start of this chat as three bullet points.", ["version 3.2 on Friday", "Priya signs off tests", "migration before web servers restart"]),
 ("I have a budget of 900 pounds for a laptop. I need at least 32 GB of memory, a matte screen, and it must weigh under 1.5 kg.", ["build.md"], "List my laptop requirements so I can paste them into an email to a shop.", ["900 pounds", "32 GB", "matte", "under 1.5 kg"]),
 ("Our book club meets on the second Thursday of each month at 7 pm in Hannah's flat. The next book is Middlemarch.", ["moe-cache.md", "multi-gpu.md"], "A new member wants to join the book club. Write them a friendly message with when and where we meet and what to read.", ["second Thursday", "7 pm", "Hannah's flat", "Middlemarch"]),
]
C2 = [
 ("I'm organising my mother's 70th birthday on 8 June at the Rose Garden restaurant. She is vegetarian and there will be 14 guests.", ["build.md"], "Back to the birthday. Write a short booking email to the restaurant with the date, the number of guests and any food requirement.", ["8 June", "14 guests", "vegetarian"]),
 ("My flat has a leaking kitchen tap. My landlord is Mr Petrov, I first reported it on 2 May, and I live at flat 12B.", ["speculative.md"], "Write a firm but polite message to my landlord about the repair, saying what is wrong, when I first reported it and which flat it is.", ["leaking kitchen tap", "2 May", "12B", "Mr Petrov"]),
 ("I train for a marathon in October. I run on Tuesdays, Thursdays and Sundays, and I have a weak left knee.", ["autoparser.md"], "Now introduce me to a new running coach in two or three sentences: my goal, my running days and my injury.", ["marathon in October", "Tuesdays, Thursdays and Sundays", "weak left knee"]),
 ("Our cafe wifi is called BlueCup, guests may use it for two hours, and it is switched off at 9 pm.", ["docker.md", "multi-gpu.md"], "Write a small table sign for guests about the wifi: its name, how long they may use it and when it is switched off.", ["BlueCup", "two hours", "9 pm"]),
 ("I teach a class of 23 pupils. We go to the science museum on 11 November, and each child must bring 6 pounds and a packed lunch.", ["function-calling.md"], "Write a note to the parents about the trip: where we go, the date, and what each child must bring.", ["science museum", "11 November", "6 pounds", "packed lunch"]),
 ("I'm selling my bike. It is a green Trek from 2019, the price is 340 pounds, and the rear brake needs replacing.", ["moe-cache.md", "docker.md"], "Write an honest advert for my bike with the make, colour, year, price and the fault.", ["Trek", "green", "2019", "340 pounds", "rear brake needs replacing"]),
 ("My daughter Aiko starts at Hill School on Monday. She has asthma, her inhaler is in her red bag, and her grandfather collects her at 3.15.", ["build.md"], "Write a note to Aiko's new teacher with her health condition, where the inhaler is, and who collects her and when.", ["asthma", "red bag", "grandfather", "3.15"]),
 ("We decided to paint the hall sage green and the study white, the painter is Lucia, and she starts on 5 April.", ["speculative.md"], "Remind me of our decorating plan: which colour for which room, who paints, and when it starts.", ["hall sage green", "study white", "Lucia", "5 April"]),
]
name = "long"
if len(sys.argv) > 1: C, name = C2, "longb"
out, meta = open(name + ".txt", "w"), []
for i, (fact, docs, q, need) in enumerate(C):
    m = [{"role": "user", "content": fact}, {"role": "assistant", "content": "Thank you, I'll keep that in mind. What would you like to do next?"}]
    for d in docs:
        m += [{"role": "user", "content": "Please read this document, I may ask about it later.\n\n" + doc(d, 1200 * (i % 3), 22000 // len(docs))}, {"role": "assistant", "content": "I have read it. It describes the options, how to set them up and some examples."}]
    m.append({"role": "user", "content": q}); ids = tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True))["input_ids"]
    print(len(ids), *ids, file=out); meta.append({"fact": fact, "q": q, "need": need, "tokens": len(ids)}); print(i, len(ids))
json.dump(meta, open(name + ".json", "w"), indent=1)

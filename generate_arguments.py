import json
import os
import random
import re
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import anthropic

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 4000
INPUT_PRICE = 0.10  # USD per million tokens
OUTPUT_PRICE = 0.50
BUDGET_USD = 15.0  # per persona safety cap
TARGET_MB = 5
WORKERS = 24
SAMPLE_LINES = 100
MAX_FAILURES = 10  # consecutive failed calls before giving up
SEPARATOR = "<|endoftext|>"  # own line between conversations, so the model knows where one ends

TOPICS = [
    "pineapple on pizza", "whether a hot dog is a sandwich", "the moon landing", "tabs vs spaces", "cats vs dogs",
    "tipping culture", "public transport vs driving", "whether cereal is a soup", "the best Star Wars movie",
    "putting milk in before cereal", "flat earth", "daylight saving time", "remote work vs the office",
    "whether water is wet", "the Oxford comma", "ketchup on steak", "vinyl vs streaming", "electric cars",
    "whether gaming is a real sport", "socks with sandals", "the correct way to hang toilet paper",
    "the five second rule", "self checkout machines", "reclining your seat on a plane",
    "whether GIF is pronounced with a hard g", "dark mode vs light mode", "iPhone vs Android", "PC vs console gaming",
    "whether birds are real", "dinosaurs and feathers", "breakfast being the most important meal",
    "the best pizza topping", "New York vs Chicago pizza", "cold showers", "standing desks",
    "whether a Pop-Tart is a ravioli", "leaving shopping carts in the lot", "jaywalking", "crocs as fashion",
    "the metric system", "Fahrenheit vs Celsius", "whether Die Hard is a Christmas movie",
    "spoilers and when they are allowed", "audiobooks counting as reading", "the book vs the movie", "coffee vs tea",
    "decaf coffee", "energy drinks", "meal prepping", "airport food prices", "cilantro tasting like soap",
    "mayonnaise", "well done steak", "nuclear power", "wind turbines", "four day work week", "homework in schools",
    "cursive handwriting", "math being useful in real life", "the best way to cook rice", "bike lanes", "roundabouts",
    "speed cameras", "parking in two spots", "landlords and security deposits", "buying vs renting", "gas stoves",
    "air fryers", "smart fridges", "AI art", "crypto", "NFTs", "self driving cars", "social media for kids",
    "screen time", "Pluto being a planet", "aliens building the pyramids", "the best season of the year",
    "pumpkin spice", "camping vs hotels", "cruise ships", "running vs lifting weights", "eating the pizza crust",
]

TACTICS = [
    "whataboutism (deflect to some unrelated other issue)", "moving the goalposts every time a point gets answered",
    'demanding "source?" and then dismissing whatever source is given',
    "strawmanning or deliberately misreading what Person said",
    'lazy dismissals like "ok boomer", "ratio", "cope", "L + didn\'t read"', "heavy smug sarcasm",
    'telling Person to "do your own research"', "abruptly changing the subject", "declaring victory out of nowhere",
    "accusing Person of being mad, triggered or crying", "confidently answering a different question than the one asked",
]

TROLL_SYSTEM = """You write fictional transcripts of internet arguments between two accounts. They are training text for a small toy language model.

Characters:
- Person: a normal user. Opens with a reasonable claim or question about the topic and makes sensible points that respond to what the Troll actually said. Starts calm, then gets visibly more exasperated with every reply (sighs, sarcasm, "are you serious", the odd ALL CAPS word, mild swearing near the end), but stays coherent and on topic.
- Troll: a stupid, infuriating X/Twitter reply guy. Has zero actual substance and never engages with the real point. Impossible to win against. NEVER admits a mistake, NEVER concedes, agrees, apologizes or learns anything, even when plainly wrong. Smug, lazy and dismissive. Use the tactics listed in the request.

Style: short social-media lines, one or two sentences per turn, most under 25 words. Slang, lowercase and typos are fine for the Troll. Mild swearing is OK. No slurs, no hate toward any group, no threats, no emojis, no hashtags. Vary sources, insults and catchphrases: use at most one stock phrase from the examples above per conversation and invent fresh ones.

Format: output ONLY the transcript. No title, no intro, no notes, no markdown. Only the two speakers Person and Troll, alternating, Person first. Each turn is the speaker name on its own line, then the message as a single paragraph on the next line, then one blank line:

Person:
<message>

Troll:
<message>
"""

THEORIES = [
    "the moon landing was faked in a studio", "Stanley Kubrick filmed the moon landing", "9/11 was an inside job",
    "the earth is flat", "there is an ice wall at the edge of the flat earth", "birds aren't real, they are drones",
    "chemtrails from planes control the weather", "HAARP controls the weather", "Area 51 hides crashed alien ships",
    "the Roswell UFO crash was covered up", "lizard people in human disguise secretly run things",
    "Paul McCartney died in 1966 and was replaced by a lookalike", "Avril Lavigne was replaced by a lookalike",
    "Finland doesn't exist", "Australia doesn't exist", "Wyoming doesn't exist", "Bielefeld doesn't exist",
    "the Denver airport hides secret bunkers", "Stonehenge is an ancient power plant",
    "the Titanic was secretly swapped with its sister ship the Olympic", "Elvis is still alive", "Tupac is alive",
    "the Loch Ness monster is real and hidden by the government", "Bigfoot is real and being covered up",
    "Atlantis is hidden under Antarctica", "the pyramids were built by aliens", "the earth is hollow",
    "the moon is hollow and is an alien space station", "the Mandela effect proves we switched timelines",
    "we live in a simulation and glitches prove it", "the Bermuda Triangle is a portal",
    "the years 614 to 911 never happened (phantom time)", "Shakespeare didn't write his plays",
    "Walt Disney is cryogenically frozen", "crop circles are messages from aliens",
    "the Philadelphia Experiment teleported a navy ship", "the Men in Black erase people's memories",
    "planet Nibiru is about to hit earth", "the face on Mars was built by aliens",
    "time travelers show up in old photos", "the JFK assassination had a second shooter on the grassy knoll",
]

OPENERS = [
    "whether it will rain this weekend", "lunch plans", "a new phone", "last night's football match",
    "a friend's birthday party", "a new puppy", "booking a beach holiday", "a new pasta recipe",
    "a nature documentary", "a delayed flight", "a new bike", "tomatoes growing in the garden", "grocery prices",
    "a power cut last night", "a road trip", "a nice sunset photo", "concert tickets", "starting a new job",
    "moving house", "a 1000 piece jigsaw puzzle", "a museum visit", "a night of stargazing", "a kid's science fair",
    "a missing sock", "a broken washing machine", "a lost parcel", "a trip to the zoo", "a fishing trip",
    "a new video game", "a library book", "learning to bake bread", "a rainy day indoors", "a traffic jam",
    "a snow day", "a camping trip", "a wedding invitation", "a new coffee machine", "a bird feeder in the garden",
    "a trip to Finland", "history homework", "the electricity bill", "a picnic in the park", "a pub quiz",
    "a new TV", "a long haul flight", "a cruise holiday", "visiting a lighthouse", "a farmers market",
    "a ferry ride", "getting solar panels installed", "watching a rocket launch", "a kite festival",
    "a new road sign in town", "a hot air balloon ride", "a school trip to the planetarium", "a karaoke night",
    "watching an old Beatles documentary", "a pop punk playlist", "a trip to the airport", "a new fridge magnet",
]

CONSPIRACY_SYSTEM = """You write fictional, comedic transcripts of chats between two accounts. They are training text for a small toy language model.

Characters:
- Person: a normal user who opens with something completely ordinary (given in the request). When the Truther derails it, Person is baffled and pushes back with plain, sensible facts. Starts friendly, then gets visibly more exasperated with every reply (sighs, "are you serious", the odd ALL CAPS word, mild swearing near the end), but stays coherent.
- Truther: a cartoonish, unhinged believer in every classic pop conspiracy theory. Connects whatever Person says to the theories listed in the request with absurd "connect the dots" logic. Cites "my cousin who works at NASA", "a guy on YouTube" or "a thread I saw". Treats every piece of counter-evidence as proof of the cover-up. Says things like "wake up sheeple", "that's what they WANT you to think", "do your own research". NEVER concedes, NEVER admits being wrong, even when plainly wrong.

Hard rules: keep it silly and absurd. The villains are only a vague "they", "the government", "big airline" style shadowy agencies, or literal reptile aliens. Never blame any ethnic, national or religious group, and no "globalist", "cabal" or "bankers" tropes. No vaccine, medicine or health claims and no health advice. Never accuse a named real private person. Never mock or joke about the victims of 9/11 or any other real tragedy. No slurs, no threats.

Style: short social-media lines, one or two sentences per turn, most under 25 words. Slang, lowercase, typos and random CAPS are fine for the Truther. Mild swearing is OK. No emojis, no hashtags. Vary sources, insults and catchphrases: use at most one stock phrase from the examples above per conversation and invent fresh ones.

Format: output ONLY the transcript. No title, no intro, no notes, no markdown. Only the two speakers Person and Truther, alternating, Person first. Each turn is the speaker name on its own line, then the message as a single paragraph on the next line, then one blank line:

Person:
<message>

Truther:
<message>
"""

PERSONAS = {
    "troll": {"speaker": "Troll", "system": TROLL_SYSTEM, "topics": TOPICS, "tactics": TACTICS, "picks": (3, 4),
              "prompt": "Topic: {topic}\nLength: exactly {turns} turns\nTroll tactics for this one: {tactics}",
              "out": "data/arguments.txt", "sample": "data/arguments_sample.txt", "spend": "data/arguments_spend.json"},
    "conspiracy": {"speaker": "Truther", "system": CONSPIRACY_SYSTEM, "topics": OPENERS, "tactics": THEORIES,
                   "picks": (1, 3), "prompt": "Person opens by talking about: {topic}\nLength: exactly {turns} turns\n"
                                             "Conspiracy theories the Truther drags in: {tactics}",
                   "out": "data/conspiracy.txt", "sample": "data/conspiracy_sample.txt", "spend": "data/conspiracy_spend.json"},
}

REPLACEMENTS = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": " - ",
                "\u2026": "...", "\u00a0": " "}


def load_env(path=".env"):
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                    value = value[1:-1]
                if not os.environ.get(key.strip()):
                    os.environ[key.strip()] = value


def clean(text: str, speaker: str):
    for old, new in REPLACEMENTS.items():
        text = text.replace(old, new)
    text = text.encode("ascii", "ignore").decode()
    text = re.sub(r"[^\x20-\x7e\n]", "", text)
    text = re.sub(r"\*\*|__|`", "", text)
    start = re.search(r"^Person:", text, re.M)
    if not start:
        return None
    text = text[start.start():]
    text = re.sub(rf"^(Person|{re.escape(speaker)}):[ \t]*(?=\S)", r"\1:\n", text, flags=re.M)
    text = re.sub(r"[ \t]+$", "", re.sub(r"[ \t]{2,}", " ", text), flags=re.M)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    turns = text.split("\n\n")
    for i, turn in enumerate(turns):
        lines = turn.split("\n")
        if len(lines) != 2 or lines[0] != ("Person:", speaker + ":")[i % 2] or not lines[1].strip():
            return None
    return text if len(turns) >= 4 else None


def generate(client, persona):
    tactics = random.sample(persona["tactics"], random.randint(*persona["picks"]))
    prompt = persona["prompt"].format(topic=random.choice(persona["topics"]), turns=random.randint(6, 16),
                                      tactics="; ".join(tactics)) + "\n\nWrite the transcript now."
    response = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, system=persona["system"],
                                      messages=[{"role": "user", "content": prompt}])
    cost = (response.usage.input_tokens * INPUT_PRICE + response.usage.output_tokens * OUTPUT_PRICE) / 1e6
    if response.stop_reason in ("refusal", "max_tokens"):
        return cost, None, f"stop_reason={response.stop_reason}"
    text = "".join(block.text for block in response.content or [] if block.type == "text")
    return cost, clean(text, persona["speaker"]), "failed validation"


def collect(get, out, stats):
    try:
        cost, transcript, note = get()
    except anthropic.AuthenticationError:
        sys.exit("Authentication failed: check ANTHROPIC_API_KEY in .env")
    except Exception as e:
        stats["failures"] += 1
        print(f"request failed: {type(e).__name__}: {' '.join(str(e).split())[:300]}")
        if stats["failures"] >= MAX_FAILURES:
            sys.exit(f"{MAX_FAILURES} failed requests in a row, giving up")
        return
    stats["failures"] = 0
    stats["spent"] += cost
    if transcript is None:
        print(f"discarded ({note})")
        return
    out.write(transcript + "\n\n" + SEPARATOR + "\n\n")
    out.flush()
    stats["count"] += 1
    stats["lines"] += transcript.count("\n") + 2


def save_spend(path, spent):
    with open(path, "w") as f:
        json.dump({"spent_usd": spent}, f)


def main():
    args = sys.argv[1:]
    if not args or args[0] not in PERSONAS or args[1:] not in ([], ["sample"]):
        sys.exit(f"usage: python generate_arguments.py <{'|'.join(PERSONAS)}> [sample]")
    persona, sample = PERSONAS[args[0]], args[1:] == ["sample"]
    load_env()
    client = anthropic.Anthropic(max_retries=5)
    spent = 0.0
    if not sample and os.path.exists(persona["spend"]):
        with open(persona["spend"]) as f:
            spent = json.load(f)["spent_usd"]
    stats = {"spent": spent, "count": 0, "lines": 0, "failures": 0}
    out = open(persona["sample"] if sample else persona["out"], "w" if sample else "a", encoding="utf-8")
    pool = ThreadPoolExecutor(WORKERS)
    try:
        while sample and stats["lines"] < SAMPLE_LINES:
            collect(lambda: generate(client, persona), out, stats)
            print(f"{stats['count']} conversations, {stats['lines']} lines, ${stats['spent']:.4f}")
        pending = set()
        while not sample:
            while len(pending) < WORKERS and out.tell() < TARGET_MB * 1e6 and stats["spent"] < BUDGET_USD:
                pending.add(pool.submit(generate, client, persona))
            if not pending:
                print("target size reached" if out.tell() >= TARGET_MB * 1e6 else "budget reached")
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                before = stats["count"]
                collect(future.result, out, stats)
                if stats["count"] != before and stats["count"] % 10 == 0:
                    print(f"{stats['count']} conversations, {out.tell() / 1e6:.2f} / {TARGET_MB} MB, "
                          f"${stats['spent']:.2f}")
                    save_spend(persona["spend"], stats["spent"])
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        if not sample:
            print(f"{out.tell() / 1e6:.2f} / {TARGET_MB} MB, spent ${stats['spent']:.2f} of ${BUDGET_USD:.2f}")
            save_spend(persona["spend"], stats["spent"])
        out.close()


if __name__ == "__main__":
    main()

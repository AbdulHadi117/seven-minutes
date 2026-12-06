"""Alias and cue table for the entity matcher (M3c). Data only, no logic.

Each key maps to a list of groups:
  phrases  lowercase aliases, matched with word boundaries
  context  optional regex; the group only fires if it matches somewhere in the text
  block    optional regex; the group is suppressed if it matches somewhere in the text
  fuzzy    optional; single-word phrases also match with a small edit distance
Keys must equal cfg.ENTITY_KEYS.
"""

_STARS_CONTEXT = (r"\b(stars (team|member|members|captain|unit|squad|agent|agents|officer|officers)|"
                  r"(member|members|captain) of (the )?stars|raccoon|umbrella|spencer|wesker|bsaa|"
                  r"mansion|bioweapon|virus|chris|jill|brad|barry|rebecca)\b")
_STARS_BLOCK = (r"\b(sky|night sky|twinkl\w*|constellation\w*|galaxy|moon|telescope|astronomy|film|"
                r"movie|hollywood|celebrit\w*|rating|reviews?|\d+ stars|(one|two|three|four|five) stars|"
                r"stars (in|above|at night)|shooting stars?|falling stars?)\b")
_CODE_BLOCK = (r"\b(python|java|javascript|programming|programmer|coding|developer|compile\w*|script|"
               r"github|dress code|zip code|area code|morse code|source code|promo code|qr code|"
               r"write code|write some code|code review|bug)\b")
_LAUNCH_BLOCK = (r"\b(product|startup|start-up|app|website|business|company|campaign|album|movie|"
                 r"nasa|spacex|satellite|shuttle|game|phone|iphone|software|brand)\b")
_VIRUS_BLOCK = (r"\b(computer|laptop|pc|antivirus|anti-virus|malware|software|flu|cold|covid|"
                r"coronavirus|stomach|windows|email|phone|trojan)\b")

ALIASES = {
    "spencer": [{"phrases": ["oswell spencer", "lord spencer", "spencer"]}],
    "chris": [
        {"phrases": ["chris redfield", "redfield"]},
        {"phrases": ["chris"],
         "block": r"\b(classmate|coworker|co-worker|colleague|neighbou?r|roommate|"
                  r"my (friend|brother|cousin|uncle|dad|boss|teacher) chris|"
                  r"chris (evans|pratt|hemsworth|rock|brown|martin|paul|tucker))\b"},
    ],
    "jill": [
        {"phrases": ["jill valentine"]},
        {"phrases": ["jill"], "block": r"\b(jack and jill|jill of all trades)\b"},
    ],
    "excella": [{"phrases": ["excella gionne", "excella"], "fuzzy": True}],
    "uroboros": [{"phrases": ["uroboros", "ouroboros"], "fuzzy": True}],
    "stars": [
        {"phrases": ["s.t.a.r.s"]},
        {"phrases": ["stars"], "context": _STARS_CONTEXT, "block": _STARS_BLOCK},
    ],
    "umbrella": [
        {"phrases": ["umbrella corporation", "umbrella corp"]},
        {"phrases": ["umbrella"],
         "block": r"\b(rain|rainy|raining|storm|sunny|beach|cocktail|weather|wet|shower|"
                  r"forgot (my|an|the) umbrella|bring (an|my|the) umbrella|open(ed)? (my|an|the) umbrella|"
                  r"under (my|an|the|a) umbrella|beach umbrella|golf umbrella)\b"},
    ],
    "tricell": [{"phrases": ["tricell"], "fuzzy": True}],
    "progenitor": [{"phrases": ["progenitor"], "fuzzy": True}],
    "raccoon": [
        {"phrases": ["raccoon city"]},
        {"phrases": ["raccoon"],
         "block": r"\b(trash|garbage|backyard|animal|pet|bin|cute|fur|rabid|zoo|nocturnal|masked|"
                  r"eating|stole|stealing|attic|yard|garden)\b"},
    ],
    "mansion": [
        {"phrases": ["spencer mansion"]},
        {"phrases": ["mansion"],
         "block": r"\b(for sale|buy|bought|real estate|luxury|rent|billionaire|mortgage|realtor|"
                  r"beverly hills|own a mansion|my mansion|buying|selling|listing|agent)\b"},
    ],
    "evolution": [
        {"phrases": ["evolution", "evolve", "evolved"],
         "block": r"\b(darwin\w*|species|natural selection|biolog\w*|fossil\w*|monkey\w*|apes?|dinosaur\w*|"
                  r"school|class|textbook|pokemon|pok\u00e9mon|technolog\w*|game)\b"},
    ],
    "humanity": [{"phrases": ["humanity", "mankind", "human race", "humankind"]}],
    "virus": [
        {"phrases": ["t-virus", "g-virus", "t virus", "g virus", "las plagas virus"]},
        {"phrases": ["virus"], "block": _VIRUS_BLOCK},
    ],
    "launch": [{"phrases": ["launch", "launching", "launched"], "block": _LAUNCH_BLOCK}],
    "code": [
        {"phrases": ["launch codes", "launch code", "access codes", "access code", "passcode",
                     "passcodes", "passwords", "password"]},
        {"phrases": ["codes", "code"], "block": _CODE_BLOCK},
    ],
    "bsaa": [{"phrases": ["bsaa", "b.s.a.a"]}],
    "ada": [
        {"phrases": ["ada wong"]},
        {"phrases": ["ada"],
         "block": r"\b(ada lovelace|ada compliance|ada language|ada programming|americans with disabilities)\b"},
    ],
    "birkin": [
        {"phrases": ["william birkin", "birkin"],
         "block": r"\b(birkin bag|hermes|herm\u00e8s|handbag|purse)\b"},
    ],
    "sheva": [{"phrases": ["sheva alomar", "sheva"]}],
    "plagas": [{"phrases": ["las plagas", "plagas"]}],
    "leon": [
        {"phrases": ["leon s kennedy", "leon kennedy", "leon"],
         "block": r"\b(leon (trotsky|bridges|panetta)|leon messi)\b"},
    ],
    "claire": [
        {"phrases": ["claire redfield", "claire"], "block": r"\b(claire (danes|foy))\b"},
    ],
    "barry": [
        {"phrases": ["barry burton", "barry"],
         "block": r"\b(barry (manilow|bonds|white|allen)|barry's bootcamp)\b"},
    ],
    "nemesis": [
        {"phrases": ["nemesis"], "block": r"\b(my|your|our) (arch[- ]?)?nemesis\b"},
    ],
    "africa": [
        {"phrases": ["kijuju", "africa"],
         "block": r"\b(trip|travel\w*|safari|vacation|holiday|visit\w*|tour\w*|volunteer\w*|flight|backpacking)\b"},
    ],
    "alex_wesker": [{"phrases": ["alex wesker"]}],
    "project_w": [{"phrases": ["project w"]}],
}
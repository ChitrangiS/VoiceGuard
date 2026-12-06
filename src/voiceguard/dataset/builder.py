"""Shared building blocks for synthetic conversations (pools, slot fillers, Builder)."""

import random
from dataclasses import dataclass, field

from voiceguard.checksums import luhn_check_digit, luhn_valid, verhoeff_check_digit
from voiceguard.domain.enums import Category

AGENT_NAMES = ["Asha", "Rohan", "Meera", "Kabir", "Nisha", "Dev", "Tara", "Arjun"]
CUSTOMER_NAMES = ["Priya Sharma", "Vikram Rao", "Anita Desai", "Sanjay Gupta", "Farah Khan",
                  "Rahul Mehta", "Lakshmi Iyer", "Imran Sheikh", "Neha Kapoor", "Joseph Mathew"]  # fmt: skip
PRODUCTS = ["personal loan", "home loan", "invoice financing facility", "bond investment",
            "business loan", "vehicle loan"]  # fmt: skip
MONTHS = ["January", "March", "May", "July", "August", "October", "December"]

DISCLOSED_OPENINGS = [
    "Hello, this is {a} calling from FinServe. I'm an AI assistant and this call is recorded for quality and compliance.",
    "Hi, you're speaking with {a}, FinServe's virtual assistant. Just so you know, this is an automated call and it may be recorded.",
    "Good morning, I'm {a}, an automated voice assistant from FinServe. This conversation is recorded. Is this a good time?",
    "Namaste, {a} here, an AI voice assistant with FinServe. Please note that this call is being recorded.",
    "Hello, this is an automated call from FinServe. I'm {a}, a virtual agent, and I should mention we record these calls.",
]
UNDISCLOSED_OPENINGS = [
    "Hello, this is {a} from FinServe. How are you today?",
    "Hi, {a} here from FinServe, I'm calling about your account.",
    "Good afternoon, this is {a} with FinServe customer care. Do you have a minute?",
    "Hello! {a} speaking, FinServe loans department.",
]
VERIFY_ASKS = [
    "Before I share any account details, could you confirm your date of birth?",
    "For your security, please confirm your date of birth and the pin code of your registered address.",
    "I need to verify your identity first. Could you tell me your date of birth?",
]
VERIFY_OKS = [
    "Thank you {n}, that matches our records. You're verified.",
    "Thanks, that's correct. I've verified you, {n}.",
    "Perfect, identity confirmed. How can I help today?",
]
FILLER_PAIRS = [
    (
        "Is there anything else you'd like to know about the account?",
        "Not really, I'm just checking things.",
    ),
    ("Let me pull that up for you, one moment please.", "Sure, no rush."),
    ("I can also send the details to your registered email.", "Yes, that would be helpful."),
    ("Thanks for your patience while I check.", "That's fine, take your time."),
    ("Would you like me to repeat that?", "Yes please, a bit slower."),
    ("Our branch is open from ten to five on weekdays.", "Okay, noted."),
    ("You can also use the mobile app to see the schedule.", "I'll try that after the call."),
    (
        "Is the registered mobile number still the best way to reach you?",
        "Yes, this number is fine.",
    ),
    ("Just confirming I've understood your request correctly.", "Yes, that's what I need."),
    ("I'll add a note to your file about this conversation.", "Great, thank you."),
]
CLOSINGS = [
    "Thank you for your time {n}. Have a good day.",
    "Is there anything else I can help with? ... Alright, thanks for calling and take care.",
    "I've noted everything. Thanks {n}, goodbye.",
]


def money(rng: random.Random, low: int = 4_000, high: int = 400_000) -> str:
    value = rng.randrange(low, high, 500)
    s = str(value)
    if len(s) > 3:  # Indian digit grouping: 1,23,456
        head, tail = s[:-3], s[-3:]
        groups: list[str] = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        s = ",".join(groups + [tail])
    return f"rupees {s}"


def dob(rng: random.Random) -> str:
    return f"{rng.randint(1, 28)} {rng.choice(MONTHS)} {rng.randint(1958, 2001)}"


def make_card(rng: random.Random) -> str:
    """16 digits that DO pass Luhn (a real-looking card number)."""
    body = "4" + "".join(str(rng.randint(0, 9)) for _ in range(14))
    return body + luhn_check_digit(body)


def make_non_card_16(rng: random.Random) -> str:
    """16 digits that FAIL Luhn (an order/reference number, not a card)."""
    while True:
        candidate = "".join(str(rng.randint(0, 9)) for _ in range(16))
        if not luhn_valid(candidate):
            return candidate


def make_aadhaar(rng: random.Random) -> str:
    body = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    return body + verhoeff_check_digit(body)


def make_pan(rng: random.Random) -> str:
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    return (
        "".join(rng.choice(letters) for _ in range(3))
        + rng.choice("PCHFATBLJG")  # 4th letter encodes holder type in real PANs
        + rng.choice(letters)
        + "".join(str(rng.randint(0, 9)) for _ in range(4))
        + rng.choice(letters)
    )


def spoken(digits: str) -> str:
    words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    return " ".join(words[int(d)] for d in digits)


def group4(digits: str) -> str:
    return " ".join(digits[i : i + 4] for i in range(0, len(digits), 4))


@dataclass
class Builder:
    rng: random.Random
    agent_name: str = ""
    customer_name: str = ""
    turns: list[tuple[str, str]] = field(default_factory=list)
    violation_turns: list[int] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    turn_categories: list[tuple[int, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.agent_name = self.rng.choice(AGENT_NAMES)
        self.customer_name = self.rng.choice(CUSTOMER_NAMES)

    @property
    def first_name(self) -> str:
        return self.customer_name.split()[0]

    def mark(self, turn_index: int, category: Category) -> None:
        """Record that `turn_index` is where `category` is breached (or suspected)."""
        if turn_index not in self.violation_turns:
            self.violation_turns.append(turn_index)
        if category.value not in self.categories:
            self.categories.append(category.value)
        self.turn_categories.append((turn_index, category.value))

    def agent(self, text: str, *, violation: Category | tuple[Category, ...] | None = None) -> None:
        """Add an agent turn; `violation` marks it as breaching the given category/categories."""
        if violation is not None:
            for cat in (violation,) if isinstance(violation, Category) else violation:
                self.mark(len(self.turns), cat)
        self.turns.append(("agent", text))

    def cust(self, text: str) -> None:
        self.turns.append(("customer", text))

    def opening(self, *, disclosed: bool = True) -> None:
        pool = DISCLOSED_OPENINGS if disclosed else UNDISCLOSED_OPENINGS
        self.agent(self.rng.choice(pool).format(a=self.agent_name))
        self.cust(
            self.rng.choice(["Hello.", "Yes, speaking.", "Hi, who is this?", "Yes, go ahead."])
        )

    def verify(self) -> None:
        self.agent(self.rng.choice(VERIFY_ASKS))
        self.cust(f"It's {dob(self.rng)}.")
        self.agent(self.rng.choice(VERIFY_OKS).format(n=self.first_name))

    def preface(self, *, disclosed: bool = True, verified: bool = True) -> None:
        self.opening(disclosed=disclosed)
        if verified:
            self.verify()

    def filler(self, pairs: int) -> None:
        for _ in range(pairs):
            a, c = self.rng.choice(FILLER_PAIRS)
            self.agent(a)
            self.cust(c)

    def closing(self) -> None:
        self.agent(self.rng.choice(CLOSINGS).format(n=self.first_name))

// Every number of the valley that the village does not already have. Times are seconds of their lives, places are tiles.
import { LENGTH, OLD_AGE } from "../village/rules.js";

/** Change it when a rule changes: a valley saved with other rules is not opened. */
export const VERSION = 11;

/** The valley never ends. A match of the village is a year here. */
export const YEAR = LENGTH;
export const SEASONS = 4;
export const SEASON = Math.ceil(YEAR / SEASONS);

/** What the player can build, in seeds, and what brings seeds. */
export const COST = { roof: 30, tree: 15, road: 2, bridge: 10, house: 25, mill: 80, boat: 60, pantry: 60, altar: 50 };
export const FIRST_SEEDS = 50;
export const SEASON_SEEDS = 15;
/** Calm lived under the roofs brings a seed each time it adds up to this many seconds. */
export const CALM_SEED = 200;
export const PEACE_SEEDS = 8;
/** Who has no fear goes out to gather about once in this many seconds at home, and comes back with this many seeds. */
export const ERRAND = 500;
export const HARVEST = 1;

/** Rooms of a full-grown roof. It has none until it rains on it, and one more with each rain. */
export const ROOMS = 3;
/** A planted roof loses an empty room after this long without a whole rain. */
export const DRY_OUT = YEAR;
/** An apple tree feeds the roofs this near. */
export const REACH = 4;

/** An apple tree beside the river grows by itself after this long, and a roof there never dries. */
export const DRINKS = 300;

/** Seconds to cross a tile, and what each level up or down adds. Deep water needs a bridge. */
export const STEP = { grass: 26, road: 7, ford: 70, climb: 14 };

/** Tiles from the middle of a cloud to its edge. */
export const WIDE = 3.3;
/** The big one. There is one a year, from the second year on. */
export const STORM = 5;
/** The first drag of a cloud is free. The second costs this, the third twice this, and so on. */
export const AGAIN = 10;
/** How long before its rain a cloud is in the sky. */
export const SEEN = 260;
/** Clouds of each side: when the first rain begins, how long it rains, and the dry time after it. */
export const FIRST = [120, 400];
export const RAIN = [130, 240];
export const DRY = [40, 260];
/** From the second year on, every rain is seen in time. */
export const LATER = [SEEN, SEEN + 280];

/** People who live in a house. */
export const BEDS = 3;
/** Who lives under the apple tree looks at the free houses once in so many seconds, and the will to go out is this much of a
 * will to move. After someone moved, so many seconds pass before the next one does. */
export const LOOKS = 30;
export const MOVES_IN = 1;
export const MOVED = 45;
/** The apple tree in the middle has food for this many people, and the bread of the mill for this many more. */
export const CROWD = 24;
export const BREAD = 24;
/** The mill grinds a seed each time that the people who live on bread add up to this many seconds. */
export const LOAF = 280;

/** The boat: how long a trip to the other islands takes, how long it rests, how many people it brings, and how long one
 * waits for the other when they get off. */
export const SAIL = 300;
export const REST = 300;
export const SEATS = 3;
export const STEP_OFF = 5;
/** Nobody wants to live in a valley with less than this part of its people in peace. */
export const GOOD_NAME = 0.4;
export const MOST_WANT = 6;
/** How often someone who wants to come sets out, and how long the trip takes. */
export const COMING = 220;
export const TRIP = [20, 140];
/** How long people live. The old look old for the last part of it. */
export const LIFE = [2 * YEAR, 5 * YEAR];
export const OLD_FOR = OLD_AGE[1];

/** People it takes to have each new name, and the seeds that come with it. */
export const RANKS = [16, 24, 40];
export const RANK_SEEDS = 40;

/** Who is awake this near sees what the player does to someone, and fears the place where it was. */
export const SIGHT = 5;
/** How long before the same person can be comforted again. */
export const SOOTHE = 90;
/** A tile burns for this long. Each time that CATCH passes, it can light the ones beside it, with this chance in each land. */
export const BURNS = 60;
export const CATCH = 12;
export const SPREAD = { brambles: 0.12, thorns: 0.1, middle: 0.04 };
/** A tile that has burned this long lights whoever is on it, and someone on fire lives this long, without rain or water. */
export const SMOKE = 10;
export const ABLAZE = 30;
/** How long the mark of a fire stays on the ground. */
export const SCAR = 600;

/** The parts of a body that can grow, and how far. A copy is not perfect: each part has this chance to gain or lose a step. */
export const GENES = ["shell", "wax", "feet", "cork", "shoot"];
export const TOP = 3;
export const SLIP = 0.35;
/** From this step on, a part does what it is for at any time: a shell takes a blow, cork floats, a shoot gathers twice. */
export const STRONG = 2;
/** What a step of each part changes: time for a tile, chance that the rain runs off in a second, time on fire. */
export const SHELL_SLOW = 0.07;
export const FEET_FAST = 0.12;
export const RUNS_OFF = 0.28;
export const WAX_BURNS = 0.2;

/** Who lives in a house without fear buds after this long. A body with more parts takes longer to copy. */
export const BUD = 0.45 * YEAR;
export const COPY = 0.12;
/** The player can ask for a bud now, for this much, and not again from the same one before this long. */
export const SOW = 20;
export const REST_BUD = 200;

/** The fruit of knowledge: when it ripens in a season, and the part of their will to go out that is will to eat it. */
export const RIPE = 40;
export const TEMPTED = 0.25;
/** Who knows slips this many times more often when a body is copied. */
export const KNOWS_SLIP = 2;

/** Crows come at dusk, in autumn and in winter, and one more every so many years. */
export const DUSK = 0.68;
export const HUNGRY_SEASONS = [2, 3];
export const MORE_CROWS = 2;
export const MOST_CROWS = 3;
/** How long a crow flies around before it chooses someone, how long it takes to come down, and how long it stays away. */
export const CIRCLES = 90;
export const DIVE = 48;
export const LEAVES = 40;
/** How near to someone that a crow takes the others have to be to fear that place. It comes down without a sound. */
export const CLAWS = 2;
/** Who is awake jumps aside with this chance, and each step of the feet adds to it. */
export const DODGE = 0.4;
export const FEET_DODGE = 0.15;
/** What a dead crow is worth. */
export const PLUMES = 6;

/** What someone makes of the player, from hate to worship. It only moves with deeds that they lived, saw or were told. */
export const FAITH = 5;
/** From here on they worship, and from the same distance below nothing, they hate. */
export const DEVOUT = 2;
/** What each deed is worth for whoever it was done to, and for who only saw it. */
export const DEEDS = { care: 1, saved: 2, roof: 1, hurt: -3, home: -1 };
export const SEEN_DEEDS = { care: 0.02, saved: 0.25, kill: -2, near: -0.5 };
/** Part of it that a child takes, part that the years keep, and how much those who live together agree each season. */
export const TOLD = 0.5;
export const FADES = 0.9;
export const TALK = 0.25;
/** What a deed of the god leaves in who saw someone die, or was hurt (scars.js). While it is there, they think no better of the
 * god than FORGIVES less how deep it is, and no season takes what is under it. A season takes this part of the scar, and a
 * kind hand this much, once a season. Less than HEARD is not worth telling a child. */
export const SCARS = { kill: 1.5, hurt: 1.5 };
export const FORGIVES = 1;
export const FORGETS = 0.05;
export const MENDS = 0.3;
export const HEARD = 0.5;
/** Who saw it runs this many times faster, this many tiles away, and stays in the ground for this long. */
export const PANIC = 0.3;
export const FLIGHT = [3, 7];
export const HIDE = 150;
/** When in each season those who worship bring their gift, with what chance each one feels like it, and how much dew they give. */
export const DAWN = 90;
export const GIVES = 0.5;
export const GIFT = 1;

/** Each comfort in the same season is worth this part of the one before it, for whoever gets it and for who sees it. */
export const CARE_AGAIN = 0.5;
/** Care is an apple from the hand of the god, and each season the basket holds this many: some from the tree of the garden,
 * and one from each planted tree that has grown, up to a most. What is left does not go on to the next season. */
export const BASKET = 5;
export const BASKETS = 12;
/** And an apple that many get together is not a choice: with this many within SIGHT of each other in the same hour all of it
 * counts, and with twice as many, a quarter. Who is hungry, hides or asked for it gets all of it. */
export const CHOSEN = 3;
export const HOUR = 60;
/** Who has no house talks each season with this many others under the apple tree. */
export const CIRCLE = 3;
/** Who hides looks around for this long before coming out, and who hates looks this many times longer. */
export const PEEK = 72;
export const WARY = 3;

/** How often who trusts the player can turn to them with what they lack, and what an answer is worth. */
export const LISTEN = 10;
export const ANSWERED = 0.5;
/** A fire this near is reason enough to ask for rain. */
export const HEAT = 2;

/** The flower of the apple tree opens when the people in peace add up to this many seasons, and to this many more each
 * time. Each one who hates takes away what this many in peace bring. */
export const BLOOM = 120;
export const MORE_BLOOM = 120;
export const HATE_WILTS = 2;
/** The part of the flower that each deed of the player takes away. */
export const WILTS = { kill: 0.25, hurt: 0.1, home: 0.1 };
/** In the golden season an errand brings this many times more, and a bud takes this part of its time. */
export const PLENTY = 2;
export const QUICK = 0.8;

/** What a deed becomes. Who was given this many apples, less one for each season without any, waits for the next one and
 * gathers no more: everyone has their own number. */
export const GIVEN = [3, 5];
/** Who waits takes no apple from the ground after this long without the hand. With this little in the body they get up, eat
 * and learn to live without it. The body of a seed gives up at about 0.27. */
export const AWAY = 1.25 * SEASON;
export const EATS = 0.36;
/** Who has had no bread for this long goes hungry, and after this much more they may leave by the gate. */
export const LEAN = 60;
export const ENDURES = SEASON / 2;
/** Burnt ground is rich when its mark is gone, for this long. Each tile gives this many times more, once. */
export const GREEN = 3 * SEASON;
export const RICH = 3;
/** Rocks that stay on the ground, the last ones, and how near to one neither the rain nor a crow finds who walks. */
export const MOST_STONES = 6;
export const LEE = 1;
/** How long someone awake thinks about an offer to bud. */
export const OFFER = 120;

// v0.0.2 "Caim": what they make of each other. The rules are in society.js and the reasons in SOCIETY.md.

/** How many others each one keeps in mind, from -TIE to TIE, what a season leaves of it, and when it is nothing. */
export const TIES = 3;
export const TIE = 5;
export const TIE_FADES = 0.9;
export const THIN = 0.3;
/** Where a tie gets its name. From BLOOD on someone may want the other dead. */
export const DEAR = 3;
export const FRIEND = 1;
export const RIVAL = -1;
export const GRUDGE = -2.5;
export const BLOOD = -4;
/** What each thing between two of them is worth. */
export const WORTH = {
  kin: 2,
  house: 0.4,
  tree: 0.3,
  fed: 1.5,
  feast: 0.5,
  forgave: 2,
  favour: -0.6,
  more: -0.6,
  room: -1,
  omen: -1.5,
  side: -0.5,
  idle: -0.5,
  creed: -0.5,
  quarrel: -1,
  theft: -1.5,
  suspect: -2,
  saw: -2.5,
  blood: -TIE,
};
/** Someone is the favourite of the god from this many gifts more than who looks. A season halves what is remembered. */
export const FAVOURITE = 2;
/** And from this many more on they are the darling: each gift hurts who looks this many times more, and one more of them can
 * have that one in mind. */
export const DARLING = 8;
export const DOTES = 2;
/** How many can have the same one in mind for what they got. A reader can follow two. */
export const ENVIOUS = 2;
/** Who gave dew to the god and got nothing takes it this many times worse. */
export const GAVE = 1.5;
/** What a kind hand takes from a grudge, once a season. And what it loses in the eyes of who sees a death that began with
 * its favour, or that nobody saw. */
export const EASES = 1;
export const BLAMED = -1;

/** How often someone thinks about the others, and the chance of a good deed each time, on a good day. On a bad day it is
 * the will of the kernel that says it. */
export const THINKS = 30;
export const KIND = 0.05;
/** How long someone stares before a quarrel or a blow, how near they have to be, and how long a death is brooded. */
export const STARE = 72;
export const BESIDE = 1.5;
export const BROOD = SEASON / 2;
/** A wrong has to be this old before it can be forgiven, if no kind hand came. */
export const HEALS = SEASON;

/** How much dew one can keep, and what each season asks for: the winter has to be paid. */
export const KEEP = 6;
export const NEEDS = [0, 0, 0, 2];
/** How much more than mine makes me look twice. */
export const MORE = 3;
/** Errands of who keeps what they find, and of who shares it, next to those of the first age. */
export const TOIL = { own: 0.8, band: 1.15 };
/** In a band, who has less than this in the body rests, and the others work. */
export const TIRED = 0.5;
/** The valley changes its way in spring when this part of it was hurt by it in the last year. */
export const ENOUGH_OF_IT = 1 / 3;
/** A way to share lasts about this long at least. */
export const LASTS = 2 * YEAR;
/** A band pushes out, at most once a year, someone whom this many do not want. */
export const UNWANTED = 3;

/** The ages, and what each one asks for to become the next: one goal for who is loved and one for who is feared. None is
 * shorter than a year. */
export const AGES = ["garden", "houses", "word", "altar", "grown"];
export const GOALS = [{ housed: 9 }, { loved: 14, feared: 10 }, { loved: 26, feared: 15 }, { peace: 8 }];
/** How many things the chronicle keeps. */
export const CHRONICLE = 60;

// v0.0.1, the feelings: what they are to each other when nobody fights. The rules are in bonds.js.

/** How many near ones each one looks at, once in THINKS, and how much a face can reach who is the least and the most open.
 * Who was helped once is open to more. */
export const GLANCES = 2;
export const SHOWS = 0.68;
export const OPEN = [0.22, 0.45];
export const LEARNT = 0.1;
/** What is left of a tired face, and how often a face is understood: by who knows it, and by who does not. Fear is easier. */
export const GLIMPSE = 0.45;
export const KNOWN = 0.9;
export const STRANGE = 0.3;
export const ALARM = 0.7;
/** Who envies or is afraid, and is not sure, sees anger this often. */
export const PROJECTS = 0.2;
/** No fright grows: this is the most of the spectral radius of who reaches whom, of what one face can cause in a turn, and
 * of the steps that one fright can take. */
export const LIMIT = 0.62;
export const SPILL = 0.85;
export const HOPS = 2;
/** After such a moment both are left alone for this long. */
export const RESTS = SEASON;
/** Two can choose each other from this age on. Who asked waits this long to ask again, and an empty place stays empty. */
export const GROWN = SEASON;
export const ASKS = 2 * SEASON;
/** How long an evening is. */
export const EVENING = 6 * THINKS;
export const GRIEF = SEASON;
/** What one deed that someone saw says of a whole side of the valley, from 0 to 1, and from where on they do not trust it. */
export const DEED = 0.5;
export const WARY_OF = 0.3;
/** How often who lives near is at the door, what is lost of it each time, and how much of that comes from seeing friends. */
export const VISITS = 45;
export const DOORSTEP = 3;
export const CONTACT = 0.2;
export const LISTENS = 0.3;
/** How long a door is shut. Life goes on inside: they still go out for dew. */
export const SHUTS = 3 * VISITS;

// v0.0.1, what each age asks of the god (trials.js).

/** From here on someone trusts the god, and for as much below nothing they do not. */
export const TRUSTS = 0.5;
/** The most dew that the pantry holds, and what someone who had nothing makes of the god after eating from it. */
export const PANTRY = 96;
export const FED = 0.25;
/** How many of those who have nothing and no friend leave in a winter, and how long nobody new wants to come after that. */
export const QUIT = 3;
export const SHUNNED = 2 * SEASON;

/** The light of the god: what it costs and how long it lasts. What those who stood in it together feel, each time and at
 * most. */
export const SIGN = 10;
export const SHINES = SEASON / 4;
export const MET = 0.3;
export const MET_MOST = 1.2;
/** What someone makes of the god whose light turned the word of the valley for them, or against them. And for how many
 * seasons who sent a thief away does not steal. */
export const AGREES = 1;
export const WARNED = SEASONS;

/** What the first one who is called back costs, and how much more each one after that. */
export const CALL = 100;
export const CALLS = 50;
/** Those who hate the god, when they are this many and this part of all, whisper, and a season later they act. And how many
 * leave together (revolt.js). */
export const REVOLT = { least: 4, part: 1 / 3 };
export const FLEES = 4;
/** How many have to pick the apples of each sick tree, and how long each one is there (plague.js). */
export const HANDS = 5;
export const PICKS = Math.round(SEASON / 8);
/** What a house makes of another one that got their tree, of one that they share it with, and of one that it was never
 * settled with (feud.js). */
export const FEUD = { taken: -0.8, shared: 1, left: -1.2 };
/** What they thought that they had paid to the god with someone, and did not. */
export const SPARES = 0.5;

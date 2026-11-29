LANGS = ["en", "fr", "de", "es", "hi"]
LANG_NAMES = {"en": "English", "fr": "French", "de": "German", "es": "Spanish", "hi": "Hindi"}
LANG_COLORS = {"en": "#2a78d6", "fr": "#eb6834", "de": "#1baf7a", "es": "#eda100", "hi": "#e87ba4"}
CALENDAR_CONCEPTS = ["weekday", "month"]

WORDS = {
    "weekday": {
        "en": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
        "fr": "lundi mardi mercredi jeudi vendredi samedi dimanche".split(),
        "de": "Montag Dienstag Mittwoch Donnerstag Freitag Samstag Sonntag".split(),
        "es": "lunes martes miércoles jueves viernes sábado domingo".split(),
        "hi": "सोमवार मंगलवार बुधवार गुरुवार शुक्रवार शनिवार रविवार".split(),
    },
    "month": {
        "en": (
            "January February March April May June "
            "July August September October November December"
        ).split(),
        "fr": (
            "janvier février mars avril mai juin "
            "juillet août septembre octobre novembre décembre"
        ).split(),
        "de": (
            "Januar Februar März April Mai Juni Juli August September Oktober November Dezember"
        ).split(),
        "es": (
            "enero febrero marzo abril mayo junio "
            "julio agosto septiembre octubre noviembre diciembre"
        ).split(),
        "hi": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split(),
    },
}

SENTENCES = {
    "weekday": {
        "en": [
            "Let's meet on {X}.",
            "The shop is closed on {X}.",
            "I will see you next {X}.",
            "The package should arrive on {X}.",
            "My favorite day of the week is {X}.",
            "The concert takes place on {X} evening.",
        ],
        "fr": [
            "On se voit {X}.",
            "Le magasin est fermé le {X}.",
            "Je te verrai {X} prochain.",
            "Le colis devrait arriver {X}.",
            "Mon jour préféré de la semaine est le {X}.",
            "Le concert a lieu {X} soir.",
        ],
        "de": [
            "Wir treffen uns am {X}.",
            "Der Laden ist am {X} geschlossen.",
            "Ich sehe dich nächsten {X}.",
            "Das Paket sollte am {X} ankommen.",
            "Mein Lieblingstag der Woche ist der {X}.",
            "Das Konzert findet am {X} statt.",
        ],
        "es": [
            "Nos vemos el {X}.",
            "La tienda está cerrada el {X}.",
            "Te veré el próximo {X}.",
            "El paquete debería llegar el {X}.",
            "Mi día favorito de la semana es el {X}.",
            "El concierto es el {X} por la noche.",
        ],
        "hi": [
            "चलो {X} को मिलते हैं।",
            "दुकान {X} को बंद रहती है।",
            "मैं तुमसे अगले {X} को मिलूँगा।",
            "पार्सल {X} तक पहुँच जाना चाहिए।",
            "हफ़्ते में मेरा पसंदीदा दिन {X} है।",
            "संगीत कार्यक्रम {X} की शाम को है।",
        ],
    },
    "month": {
        "en": [
            "She was born in {X}.",
            "The festival happens every year in {X}.",
            "It always rains a lot in {X}.",
            "The report is due at the end of {X}.",
            "My favorite month is {X}.",
            "The trip is planned for early {X}.",
        ],
        "fr": [
            "Elle est née en {X}.",
            "Le festival a lieu chaque année en {X}.",
            "Il pleut beaucoup en {X}.",
            "Le rapport est dû fin {X}.",
            "Mon mois préféré est {X}.",
            "Le voyage est prévu début {X}.",
        ],
        "de": [
            "Sie wurde im {X} geboren.",
            "Das Fest findet jedes Jahr im {X} statt.",
            "Im {X} regnet es viel.",
            "Der Bericht ist Ende {X} fällig.",
            "Mein Lieblingsmonat ist der {X}.",
            "Die Reise ist für Anfang {X} geplant.",
        ],
        "es": [
            "Ella nació en {X}.",
            "El festival se celebra cada año en {X}.",
            "Llueve mucho en {X}.",
            "El informe vence a finales de {X}.",
            "Mi mes favorito es {X}.",
            "El viaje está previsto para principios de {X}.",
        ],
        "hi": [
            "उसका जन्म {X} में हुआ था।",
            "यह त्योहार हर साल {X} में मनाया जाता है।",
            "यहाँ {X} में बहुत बारिश होती है।",
            "रिपोर्ट {X} के अंत तक जमा करनी है।",
            "मेरा पसंदीदा महीना {X} है।",
            "यात्रा {X} की शुरुआत में तय है।",
        ],
    },
}

PROMPTS = {
    "weekday": {
        "en": [
            "If today is {X}, then tomorrow is",
            "Today is {X}. Tomorrow will be",
        ],
        "fr": [
            "Si aujourd'hui c'est {X}, alors demain c'est",
            "Aujourd'hui, c'est {X}. Demain, ce sera",
        ],
        "de": [
            "Wenn heute {X} ist, dann ist morgen",
            "Heute ist {X}. Morgen ist",
        ],
        "es": [
            "Si hoy es {X}, entonces mañana es",
            "Hoy es {X}. Mañana será",
        ],
        "hi": [
            "अगर आज {X} है, तो कल",
            "आज {X} है। कल",
        ],
    },
    "month": {
        "en": [
            "The month after {X} is",
            "If this month is {X}, next month is",
        ],
        "fr": [
            "Le mois après {X} est",
            "Si ce mois-ci est {X}, le mois prochain est",
        ],
        "de": [
            "Der Monat nach {X} ist der",
            "Wenn dieser Monat {X} ist, ist der nächste Monat der",
        ],
        "es": [
            "El mes después de {X} es",
            "Si este mes es {X}, el próximo mes es",
        ],
        "hi": [
            "साल में {X} के बाद आने वाला महीना",
            "अगर यह महीना {X} है, तो अगला महीना",
        ],
    },
}


def place_word(template, word):
    pre, post = template.split("{X}")
    return dict(text=pre + word + post, start=len(pre), end=len(pre) + len(word))


def sentence_rows(concept, langs=LANGS):
    rows = []
    for lang in langs:
        for ti, template in enumerate(SENTENCES[concept][lang]):
            for vi, word in enumerate(WORDS[concept][lang]):
                split = "train" if ti < 4 else "test"
                rows.append(
                    dict(
                        concept=concept,
                        lang=lang,
                        value_idx=vi,
                        template=ti,
                        split=split,
                        **place_word(template, word),
                    )
                )
    return rows


def prompt_rows(concept, lang):
    V = len(WORDS[concept][lang])
    rows = []
    for ti, template in enumerate(PROMPTS[concept][lang]):
        for vi, word in enumerate(WORDS[concept][lang]):
            rows.append(
                dict(
                    lang=lang,
                    value_idx=vi,
                    answer_idx=(vi + 1) % V,
                    template=ti,
                    **place_word(template, word),
                )
            )
    return rows


def concept_lang_ids(rows, concept, lang):
    return [i for i, r in enumerate(rows) if r["concept"] == concept and r["lang"] == lang]

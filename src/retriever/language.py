from lingua import Language, LanguageDetectorBuilder

_detector = LanguageDetectorBuilder.from_languages(
    Language.ENGLISH,
    Language.PERSIAN,
).build()


def detect_language(text: str, default: str = "English") -> str:
    if not text or not text.strip():
        return default

    language = _detector.detect_language_of(text)

    if language == Language.ENGLISH:
        return "English"

    if language == Language.PERSIAN:
        return "Persian"

    return default

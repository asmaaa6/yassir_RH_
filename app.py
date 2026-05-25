import re
from datetime import datetime

from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pypdf import PdfReader


app = Flask(__name__)
app.secret_key = "dev-secret-change-me"


# -----------------------------
# "Base de données" simulée
# -----------------------------
# Offres: liste de dicts
OFFRES = [
    {
        "id": 1,
        "titre": "Développeur Backend",
        "entreprise": "Yasssir RH",
        "lieu": "Alger",
        "contrat": "CDI",
        "experience": "2-4 ans",
        "formation": "Licence Informatique",
        "salaire": "8000 - 10000 DZD",
        "competences": ["Python", "SQL", "API REST", "Django", "PostgreSQL"],
        "created_at": datetime(2026, 4, 10, 10, 30, 0),
    },
    {
        "id": 2,
        "titre": "Data Analyst",
        "entreprise": "Acme Data",
        "lieu": "Oran",
        "contrat": "CDD",
        "experience": "1-2 ans",
        "formation": "Master Data Science",
        "salaire": "6000 - 8000 DZD",
        "competences": ["SQL", "Python", "Power BI", "Statistiques", "KPI"],
        "created_at": datetime(2026, 4, 20, 14, 0, 0),
    },
]

# Candidats: liste de dicts
# (texte CV) On stocke des champs textuels pour le matching TF-IDF
CANDIDATS = [
    {
        "id": 1,
        "nom": "Sara Benali",
        "titre": "Backend Developer",
        "email": "sara@example.com",
        "cv_text": """
        Compétences: Python, Django, API REST, PostgreSQL, SQL, Docker.
        Expérience: 3 ans en développement backend.
        Formation: Licence Informatique.
        Langues: Arabe, Français, Anglais.
        Projets: services web, intégrations API, optimisation requêtes SQL.
        """.strip(),
    },
    {
        "id": 2,
        "nom": "Yanis Khelifi",
        "titre": "Data Analyst",
        "email": "yanis@example.com",
        "cv_text": """
        Compétences: SQL, Python, Power BI, Statistiques, KPI.
        Expérience: 2 ans en analyse de données.
        Formation: Master Data Science.
        Langues: Français, Anglais.
        """.strip(),
    },
    {
        "id": 3,
        "nom": "Lina Saidi",
        "titre": "Software Engineer",
        "email": "lina@example.com",
        "cv_text": """
        Compétences: Java, Spring, API REST, MySQL.
        Expérience: 4 ans en backend.
        Formation: Licence Informatique.
        Langues: Arabe, Français.
        """.strip(),
    },
]


# -----------------------------
# Helpers
# -----------------------------

def normalize_text(s: str) -> str:
    import unicodedata

    s = s or ""
    s = s.lower()

    # Strip accents to make matching robust (ex: "français" -> "francais")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))

    # Replace punctuation by spaces
    s = re.sub(r"[^a-z0-9\s\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_competences(raw: str):
    # Raw exemple: "Python, SQL, API REST"
    if not raw:
        return []
    parts = [p.strip() for p in re.split(r"[,\n;|]", raw) if p.strip()]
    # garde unique, simple
    seen = set()
    out = []
    for p in parts:
        key = normalize_text(p)
        if key and key not in seen:
            seen.add(key)
            out.append(p)
    return out


def extract_langues_candidates(cv_text: str):
    # Simple extraction: repère mots-clés
    # (objectif: sous-score Langues)
    text = normalize_text(cv_text)
    langs = []

    # Note: normalize_text removes accents, so "français" becomes "francais".
    keywords = ["anglais", "francais", "arabe", "arabic", "english", "french"]
    for lang in keywords:
        if lang in text:
            langs.append(lang)

    return list(dict.fromkeys(langs))


def compute_subscore(cv_text: str, offer_text: str):
    """Renvoie un score 0..100 via TF-IDF cosine."""
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform([cv_text, offer_text])
    cos = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    cos = max(0.0, min(1.0, float(cos)))
    return int(round(cos * 100))


def get_offre(offre_id: int):
    return next((o for o in OFFRES if o["id"] == offre_id), None)


def get_candidat(candidat_id: int):
    return next((c for c in CANDIDATS if c["id"] == candidat_id), None)


# -----------------------------
# Auth (session)
# -----------------------------

def login_required(fn):
    from functools import wraps

    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("recruteur_authed"):
            return redirect(url_for("login"))
        return fn(*args, **kwargs)

    return wrapper


# -----------------------------
# Routes
# -----------------------------

@app.route("/", methods=["GET"])
def accueil():
    return render_template("index.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        if email == "recruteur@ummto.dz" and password == "tizi2026":
            session["recruteur_authed"] = True
            session["recruteur_email"] = email
            return redirect(url_for("dashboard"))
        flash("Identifiants invalides.", "error")
    return render_template("login.html")


@app.route("/dashboard")
@login_required
def dashboard():
    offres_count = len(OFFRES)
    offres_recent = sorted(OFFRES, key=lambda o: o["created_at"], reverse=True)
    candidats_recent = CANDIDATS
    return render_template(
        "dashboard.html",
        offres_count=offres_count,
        offres_recent=offres_recent,
        candidats_recent=candidats_recent,
        contrat_options=["CDI", "CDD", "Stage", "Alternance"],
    )


@app.route("/offres/supprimer", methods=["POST"])
@login_required
def supprimer_offre():
    offre_id_raw = request.form.get("offre_id")
    next_url = request.form.get("next") or url_for("dashboard")
    try:
        offre_id = int(offre_id_raw)
    except Exception:
        flash("Offre invalide.", "error")
        return redirect(next_url)

    global OFFRES
    before = len(OFFRES)
    OFFRES = [o for o in OFFRES if o.get("id") != offre_id]
    if len(OFFRES) == before:
        flash("Offre introuvable.", "error")
    else:
        flash("Offre supprimée.", "success")
    return redirect(next_url)


@app.route("/candidats/supprimer", methods=["POST"])
@login_required
def supprimer_candidat():
    candidat_id_raw = request.form.get("candidat_id")
    next_url = request.form.get("next") or url_for("dashboard")
    try:
        candidat_id = int(candidat_id_raw)
    except Exception:
        flash("Candidat invalide.", "error")
        return redirect(next_url)

    global CANDIDATS
    before = len(CANDIDATS)
    CANDIDATS = [c for c in CANDIDATS if c.get("id") != candidat_id]
    if len(CANDIDATS) == before:
        flash("Candidat introuvable.", "error")
    else:
        flash("Candidat supprimé.", "success")
    return redirect(next_url)


@app.route("/offres/creer", methods=["POST"])
@login_required
def creer_offre():
    titre = (request.form.get("titre") or "").strip()
    entreprise = (request.form.get("entreprise") or "").strip()
    lieu = (request.form.get("lieu") or "").strip()
    contrat = (request.form.get("contrat") or "").strip()
    experience = (request.form.get("experience") or "").strip()
    formation = (request.form.get("formation") or "").strip()
    salaire = (request.form.get("salaire") or "").strip()
    competences_raw = (request.form.get("competences") or "").strip()
    competences = split_competences(competences_raw)

    if not titre or not entreprise or not lieu or not contrat:
        flash("Veuillez remplir les champs requis.", "error")
        return redirect(url_for("dashboard"))

    new_id = max([o["id"] for o in OFFRES] or [0]) + 1
    OFFRES.append(
        {
            "id": new_id,
            "titre": titre,
            "entreprise": entreprise,
            "lieu": lieu,
            "contrat": contrat,
            "experience": experience,
            "formation": formation,
            "salaire": salaire,
            "competences": competences,
            "created_at": datetime.utcnow(),
        }
    )
    flash("Offre créée avec succès.", "success")
    return redirect(url_for("dashboard"))


@app.route("/matcher/<int:offre_id>")
@login_required
def choisir_candidat(offre_id: int):
    offre = get_offre(offre_id)
    if not offre:
        flash("Offre introuvable.", "error")
        return redirect(url_for("dashboard"))
    return render_template("choisir_candidat.html", offre=offre, candidats=CANDIDATS)


@app.route("/calculer-match", methods=["POST"])
@login_required
def calculer_match():
    # 1) RÉCUPÉRATION DES DONNÉES
    try:
        offre_id = int(request.form.get("offre_id"))
    except Exception:
        flash("Offre invalide.", "error")
        return redirect(url_for("dashboard"))

    candidat_id = request.form.get("candidat_id")
    file = request.files.get("cv_pdf")

    offre = get_offre(offre_id)
    if not offre:
        flash("Offre introuvable.", "error")
        return redirect(url_for("dashboard"))

    # 2) LOGIQUE D'EXCLUSION MUTUELLE
    texte_cv = ""
    candidat = None

    # CAS A (Upload)
    if file and file.filename != "":
        try:
            reader = PdfReader(file)
            extracted_pages = []
            for page in reader.pages:
                extracted_pages.append(page.extract_text() or "")
            texte_cv = "\n".join(extracted_pages).strip()

            if not texte_cv:
                flash("Impossible de lire le PDF: aucun texte extractible.", "error")
                return redirect(url_for("choisir_candidat", offre_id=offre_id))

            candidat = {"nom": file.filename, "texte": texte_cv}
        except Exception as e:
            flash(
                "Impossible de lire le PDF. Vérifiez que le PDF contient du texte (pas un scan).",
                "error",
            )
            app.logger.exception(e)
            return redirect(url_for("choisir_candidat", offre_id=offre_id))

    # CAS B (Sélection existante)
    if not texte_cv:
        try:
            candidat_id_int = int(candidat_id)
        except Exception:
            flash("Veuillez sélectionner un candidat ou uploader un CV PDF.", "error")
            return redirect(url_for("choisir_candidat", offre_id=offre_id))

        candidat = get_candidat(candidat_id_int)
        if not candidat:
            flash("Candidat introuvable.", "error")
            return redirect(url_for("choisir_candidat", offre_id=offre_id))

        texte_cv = candidat.get("cv_text", "")

    if not texte_cv:
        flash("Veuillez fournir un CV valide (upload ou sélection).", "error")
        return redirect(url_for("choisir_candidat", offre_id=offre_id))

    # 3) ALGORITHME DE MATCHING (TF-IDF)
    import unicodedata

    def _normalize_accents_only(s: str) -> str:
        s = s or ""
        s = s.lower()
        s = unicodedata.normalize("NFKD", s)
        s = "".join(ch for ch in s if not unicodedata.combining(ch))
        return s

    texte_cv_norm = _normalize_accents_only(texte_cv)

    offer_competences_text = " ".join(offre.get("competences", []))
    offer_experience_text = offre.get("experience", "")
    offer_formation_text = offre.get("formation", "")

    competences_score = compute_subscore(
        cv_text=normalize_text(texte_cv_norm),
        offer_text=normalize_text(offer_competences_text),
    )
    experience_score = compute_subscore(
        cv_text=normalize_text(texte_cv_norm),
        offer_text=normalize_text(offer_experience_text),
    )
    formation_score = compute_subscore(
        cv_text=normalize_text(texte_cv_norm),
        offer_text=normalize_text(offer_formation_text),
    )

    # Langues (garde de la logique actuelle)
    cv_lang_text = " ".join(extract_langues_candidates(texte_cv_norm))

    offer_text_lower = normalize_text(offer_competences_text + " " + offer_competences_text)
    langues_demandes = []
    for lang in ["anglais", "francais", "arabe", "english", "french"]:
        if lang in offer_text_lower:
            langues_demandes.append(lang)
    if not langues_demandes:
        langues_demandes = ["anglais"]

    offer_lang_text = " ".join(langues_demandes)
    langues_score = compute_subscore(
        cv_text=normalize_text(cv_lang_text),
        offer_text=normalize_text(offer_lang_text),
    )

    global_score = int(
        round(
            0.5 * competences_score
            + 0.2 * experience_score
            + 0.2 * formation_score
            + 0.1 * langues_score
        )
    )

    # Heuristique: compétences manquantes
    cv_norm = normalize_text(texte_cv_norm)
    competences_missing = []
    for comp in offre.get("competences", []):
        key = normalize_text(comp)
        if key and key not in cv_norm:
            competences_missing.append(comp)

    competences_missing = competences_missing[:8]

    matched_competences = [c for c in offre.get("competences", []) if c not in competences_missing]
    points_forts = matched_competences[:4] if matched_competences else ["Compétences pertinentes"]
    points_a_ameliorer = competences_missing[:4] if competences_missing else [
        "Améliorer la précision du profil"
    ]

    return render_template(
        "resultats.html",
        global_score=global_score,
        competences_score=competences_score,
        experience_score=experience_score,
        formation_score=formation_score,
        langues_score=langues_score,
        competences_missing=competences_missing,
        points_forts=points_forts,
        points_a_ameliorer=points_a_ameliorer,
        offre=offre,
        candidat=candidat,
    )


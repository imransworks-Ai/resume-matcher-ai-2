"""Unit tests for taxonomy loading and boundary-safe skill extraction."""

from __future__ import annotations

import pytest

from matcher.taxonomy.normalizer import compile_skill_pattern, extract_skills, load_taxonomy


def test_taxonomy_size_and_uniqueness() -> None:
    taxonomy = load_taxonomy()
    assert len(taxonomy) >= 60

    all_aliases = [alias for aliases in taxonomy.values() for alias in aliases]
    assert len(all_aliases) >= 80

    normalized = [" ".join(alias.strip().lower().split()) for alias in all_aliases]
    assert all(normalized)
    assert len(normalized) == len(set(normalized))


def test_starter_example_resume_vs_jd() -> None:
    resume = extract_skills("NodeJS, Vue 3, C++, sklearn")
    jd = extract_skills("Node.js, Vue.js, C++, scikit-learn")

    expected = ["cpp", "nodejs", "scikit-learn", "vue"]
    assert resume["canonical_skills"] == expected
    assert jd["canonical_skills"] == expected
    assert resume["matched_aliases"] == ["NodeJS", "Vue 3", "C++", "sklearn"]
    assert jd["matched_aliases"] == ["Node.js", "Vue.js", "C++", "scikit-learn"]


def test_punctuation_skill_cpp() -> None:
    result = extract_skills("Experienced in C++, cpp, and C++.")
    assert result["canonical_skills"] == ["cpp"]
    assert result["matched_aliases"] == ["C++", "cpp"]


def test_punctuation_skill_csharp() -> None:
    result = extract_skills("Built backend APIs using C# and csharp.")
    assert result["canonical_skills"] == ["csharp"]
    assert result["matched_aliases"] == ["C#", "csharp"]


def test_punctuation_skill_dotnet() -> None:
    result = extract_skills("Worked on .NET, .NET Core, and ASP.NET Core; never example.net.")
    assert result["canonical_skills"] == ["dotnet"]
    assert result["matched_aliases"] == [".NET", ".NET Core", "ASP.NET Core"]
    assert extract_skills("Check example.net for details.")["canonical_skills"] == []


def test_punctuation_skill_nodejs_variants() -> None:
    result = extract_skills("Node.js, NodeJS, node js, node  js")
    assert result["canonical_skills"] == ["nodejs"]
    assert result["matched_aliases"] == ["Node.js", "NodeJS", "node js", "node  js"]


def test_punctuation_skill_cicd() -> None:
    result = extract_skills("CI/CD, ci-cd, continuous integration")
    assert result["canonical_skills"] == ["ci-cd"]
    assert result["matched_aliases"] == ["CI/CD", "ci-cd", "continuous integration"]


def test_go_false_positive_traps() -> None:
    result = extract_skills(
        "Google Sheets & good leadership; going to optimize MongoDB and Django."
    )
    assert "go" not in result["canonical_skills"]
    assert result["canonical_skills"] == ["django", "mongodb"]


def test_go_true_positive() -> None:
    result = extract_skills("Built CLI tools in Go and golang. Ready for go.")
    assert result["canonical_skills"] == ["go"]
    assert result["matched_aliases"] == ["Go", "golang", "go"]


def test_r_false_positive_traps() -> None:
    result = extract_skills("React, REST API, Redis, Rust, PostgreSQL, Docker, Airflow.")
    assert "r" not in result["canonical_skills"]
    assert result["canonical_skills"] == [
        "airflow",
        "docker",
        "postgresql",
        "react",
        "redis",
        "rest-api",
        "rust",
    ]


def test_r_true_positive() -> None:
    result = extract_skills("Statistical modeling with R, R programming, and SQL.")
    assert result["canonical_skills"] == ["r", "sql"]
    assert result["matched_aliases"] == ["R", "R programming", "SQL"]
    assert extract_skills("Experienced in R.")["canonical_skills"] == ["r"]


def test_short_alias_and_boundary_traps() -> None:
    text = (
        "NumPy, SciPy, Jupyter, JSON, JSX, TSX, HTML, XML, YAML, email, main, tests, "
        "assets, digital, UTF-8, reactivated, expressed, Spring 2025, the rest of the team, "
        "file.py, main.go, app.js, go.mod, C+++, C##"
    )
    result = extract_skills(text)
    assert result["canonical_skills"] == ["html", "numpy"]


def test_duplicates_are_deduplicated_and_sorted() -> None:
    result = extract_skills("Python, python, PYTHON, py, python3, Python, Docker, Docker")
    assert result["canonical_skills"] == ["docker", "python"]
    assert result["matched_aliases"] == ["Python", "python", "PYTHON", "py", "python3", "Docker"]


def test_longest_alias_wins_no_submatch_inflation() -> None:
    result = extract_skills(
        "GitHub Actions, Postgre Sql, ASP.NET Core, React Native, Django REST Framework"
    )
    assert result["canonical_skills"] == [
        "django-rest-framework",
        "dotnet",
        "github-actions",
        "postgresql",
        "react-native",
    ]


@pytest.mark.parametrize("raw", ["", "   ", "\n\t  ", None])
def test_empty_and_whitespace_inputs(raw: str | None) -> None:
    assert extract_skills(raw) == {"canonical_skills": [], "matched_aliases": []}  # type: ignore[arg-type]


def test_no_matching_skills_text() -> None:
    result = extract_skills("Strong communication, teamwork, mentoring, and Google Sheets budgeting.")
    assert result == {"canonical_skills": [], "matched_aliases": []}


def test_extra_internal_spaces_do_not_cross_newlines() -> None:
    spaced = extract_skills("Worked with Vue   3 and scikit\tlearn. Built APIs using Node  JS.")
    assert spaced["canonical_skills"] == ["nodejs", "scikit-learn", "vue"]

    newline_case = extract_skills("I know Vue\n3 years of backend work")
    assert newline_case["canonical_skills"] == ["vue"]
    assert newline_case["matched_aliases"] == ["Vue"]


def test_slash_and_parentheses_delimiters() -> None:
    result = extract_skills("(Python/SQL), HTML5/CSS3, Git/GitHub, (Docker)")
    assert result["canonical_skills"] == [
        "css",
        "docker",
        "git",
        "github",
        "html",
        "python",
        "sql",
    ]


def test_week1_synthetic_data_variants() -> None:
    messy = ", ".join(
        [
            "python ",
            "Node.js",
            "NodeJS",
            "Postgres",
            "psql",
            "Amazon Web Services",
            "aws cloud ",
            "sklearn ",
            "K8s ",
            "Ubuntu Linux",
            "Tensor Flow",
            "GitHub Actions",
        ]
    )
    result = extract_skills(messy)
    assert result["canonical_skills"] == [
        "aws",
        "github-actions",
        "kubernetes",
        "linux",
        "nodejs",
        "postgresql",
        "python",
        "scikit-learn",
        "tensorflow",
    ]


def test_custom_taxonomy_duplicate_alias_raises() -> None:
    with pytest.raises(ValueError, match="Duplicate alias"):
        compile_skill_pattern({"python": ["py"], "other": ["PY"]})

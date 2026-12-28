"""Bridge ordinary mathematical operations into the shared semantic procedure."""
import pytest

from core.cognition import number_program
from core.cognition.number_program import lower_number_program
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.cognition.words_of_numbers import PendingNumberOperation
from core.learning.procedure_induction import Instruction, Program
from core.learning.semantic_program_floor import semantic_program_structural_key

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("text, answer", [
    ("Find the sum of the roots of $z^2-7z+12=0$.", "7"),
    ("Could you find the sum of the roots of $z^2-7z+12=0$?", "7"),
    ("Would you determine the sum of the roots of $z^2-7z+12=0$?", "7"),
    ("Could you not find the sum of the roots of $z^2-7z+12=0$?", None),
    ('Mira asked, "Could you find the sum of the roots of $z^2-7z+12=0$?"', None),
    ("When could you find the sum of the roots of $z^2-7z+12=0$?", None),
    ("Could you find the sum of the roots of $z^2-7z+12=0$ and email me?", None),
    ("What is the square of the sum of the solutions to $z^2-7z+12=0$?", "49"),
    ("Find the sum of the positive integer solutions to $z^2<30$.", "15"),
    (r"Find the sum of the positive integer solutions below 25 to $5z\equiv 3\pmod{7}$.", "50"),
    ("Find the difference between the largest solution of $x^2=81$ and the largest solution of $x^2=4$.", "7"),
    ("Find the difference between the largest solution of $x^2=4$ and the largest solution of $x^2=81$.", "-7"),
    ("What is the product of the sum of the positive divisors of 6 and the sum of the positive divisors of 8?", "180"),
    ("Find the product of the real solutions of $t^2+1=0$.", None),
    ("Find the sum of the roots of $z^2-7z+12=0$ and use them to update the document.", None),
])
def test_operands_keep_their_scope_and_roles_in_ordinary_language(text, answer):
    reading = asked_in_numbers(words_of(text), text)
    result = reading and come_to(reading)
    assert (result and result[0]) == answer


def test_the_mathematical_turn_runs_the_existing_semantic_program_compiler(monkeypatch):
    compile_real = number_program.compile_source_independent_program_to_floor
    seen = []

    def record(program, public_inputs, **kwargs):
        seen.append((program, public_inputs))
        return compile_real(program, public_inputs, **kwargs)

    monkeypatch.setattr(number_program, "compile_source_independent_program_to_floor", record)
    text = "Find the square of the product of the positive integer solutions to $b^2<5$."
    result = come_to(asked_in_numbers(words_of(text), text))
    assert result and result[0] == "4"
    assert seen
    for program, inputs in seen:
        assert tuple(sorted(inputs)) == (1, 2)
        assert len(program.instructions) == 2 and program.instructions[1].args == (2, 2)


def test_the_shape_can_use_new_values_and_different_operator_word_order():
    expression = PendingNumberOperation("square", (PendingNumberOperation("difference", (8, 3)),))
    compiled = lower_number_program(expression)
    shared = Program(2, (Instruction("sub", (0, 1)), Instruction("mul", (2, 2))))
    assert compiled.program == shared
    assert compiled.execute("square the difference between 8 and 3").result == 25
    changed = lower_number_program(PendingNumberOperation("square", (PendingNumberOperation("difference", (5, -2)),)))
    assert changed.execute("the square of the difference between 5 and -2").result == 49
    assert semantic_program_structural_key(changed.program) == semantic_program_structural_key(compiled.program)
    assert semantic_program_structural_key(Program(2, (Instruction("sub", (1, 0)), Instruction("mul", (2, 2))))) != (
        semantic_program_structural_key(compiled.program)
    )


def test_an_ordinary_wording_passes_its_bound_algebra_to_the_actual_verifier(monkeypatch):
    from core.cognition import polynomial_domain

    prove = polynomial_domain.prove_polynomial_value
    checked = []

    def trace(premises, target, width):
        answer = prove(premises, target, width)
        checked.append(answer)
        return answer

    monkeypatch.setattr(polynomial_domain, "prove_polynomial_value", trace)
    text = "Let $p+q=11$. Suppose $pq=18$. Determine the sum of the squares of $p$ and $q$."
    outcome = come_to(asked_in_numbers(words_of(text), text))
    assert outcome and outcome[0] == "85"
    assert any(proof and proof.value == 85 for proof in checked)


@pytest.mark.parametrize("asked, expected", [
    ("Find the range of $f$.", r"[3,5]"),
    ("Could you find the domain of $f$?", r"(-\infty,4)"),
    ("What is $f(2)$?", "3"),
    ("What is $f(4)$?", None),
])
def test_case_notation_reaches_the_ordinary_mathematical_reader(asked, expected):
    text = r"Let $f(x)=\begin{cases}5 & x<2 \\ x+1 & x<4 \end{cases}$. " + asked
    readings = asked_in_numbers(words_of(text), text)
    result = readings and come_to(readings)
    assert (result and result[0]) == expected


@pytest.mark.parametrize("rule, question, expected", [
    (r"f(n)=\begin{cases}1 & n=0 \\ n f(n-1) & n>0 \end{cases}", "What is $f(25)$?", "15511210043330985984000000"),
    (r"g(k)=\begin{cases}k & 0\le k<2 \\ g(k-1)+g(k-2) & k\ge 2 \end{cases}",
     "Could you find $g(20)$?", "6765"),
    (r"h(n)=\begin{cases}42 & n=0 \\ h(n) & n>0 \end{cases}", "Find $h(1)$.", None),
    (r"f(n)=\begin{cases}7 & n=0 \\ f(n-2)+3 & n>0 \end{cases}", "Find $f(19)$.", None),
])
def test_closed_function_rules_flow_through_the_math_reader(rule, question, expected):
    text = f"Let ${rule}$. {question}"
    readings = asked_in_numbers(words_of(text), text)
    result = readings and come_to(readings)
    assert (result and result[0]) == expected


@pytest.mark.parametrize("asked, expected", [
    (r"How many integer solutions to $1\le x\le 1000000000000$?", "1000000000000"),
    (r"Find the sum of the integer solutions of $1\le x\le 1000000000000$.", "500000000000500000000000"),
    (r"What is the mean of the integer solutions to $-10<x<1000000000$?", "499999995"),
    (r"Find the median of the integer solutions of $0\le y\le 2000000000$.", "1000000000"),
    (r"Find the sum of the integer solutions greater than 4 to $-3<y\le 1000000000$.", "500000000499999990"),
    (r"How many integer solutions of $y^2<2$?", "3"),
    (r"How many integer solutions to $3<x<4$?", "0"),
    (r"Find the sum of the positive integer solutions to $x>1$.", None),
])
def test_integer_projection_across_complete_regions(asked, expected):
    readings = asked_in_numbers(words_of(asked), asked)
    result = readings and come_to(readings)
    assert (result and result[0]) == expected


@pytest.mark.parametrize("text, expected", [
    ("How many positive integers less than 10000000 are divisible by both 6 and 15?", "333333"),
    ("What is the sum of the positive multiples of 6 below 10000000 that are also multiples of 15?", "1666668333330"),
    ("Find the sum of the positive integers less than 10000000 that leave a remainder of 4 when divided by 6.", "8333328333334"),
    ("Let $n$ be an integer greater than 0 and less than 10000000. $n$ leaves a remainder of 4 when divided by 6. "
     "How many possible values of $n$?", "1666666"),
    ("How many positive integers less than 10000000 are divisible by 6 and leave a remainder of 4 when divided by 9?", "0"),
    ("How many positive odd integers less than 10000000 are divisible by 5?", "1000000"),
    ("How many positive even integers less than 10000000 are divisible by 5?", "999999"),
    ("How many positive prime integers less than 10000000 are divisible by 5?", None),
    ("What is the sum of the multiples of 30 below 10000000?", None),
])
def test_long_ranges_obey_each_predicate(text, expected):
    readings = asked_in_numbers(words_of(text), text)
    answer = readings and come_to(readings)
    assert (answer and answer[0]) == expected


@pytest.mark.parametrize("text, expected", [
    (r"The matrices $\begin{pmatrix} a & 0 \\ 0 & 5 \end{pmatrix}$ and "
     r"$\begin{pmatrix} 1/3 & 0 \\ 0 & b \end{pmatrix}$ are inverses of each other. "
     r"Find the ordered pair $(a,b)$.", r"(3, \frac{1}{5})"),
    (r"Given $\begin{pmatrix} p+q & 2p-q \\ 0 & 4 \end{pmatrix}=\begin{pmatrix} 7 & 5 \\ 0 & 4 \end{pmatrix}$, "
     r"could you find $p-q$?", "1"),
    (r"The matrices $\begin{pmatrix} a & 0 \\ 0 & 5 \end{pmatrix}$ and "
     r"$\begin{pmatrix} 0 & 0 \\ 0 & b \end{pmatrix}$ are inverses. Find $a$.", None),
    (r"Find $(2,3)$.", None),
])
def test_matrix_facts_compose_with_ordinary_queries(text, expected):
    readings = asked_in_numbers(words_of(text), text)
    answer = readings and come_to(readings)
    assert (answer and answer[0]) == expected

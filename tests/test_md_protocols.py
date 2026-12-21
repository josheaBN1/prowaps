from __future__ import annotations

import shutil

import pytest

from conftest import PDB
from prowaps import Experiment
from prowaps.MD import protocol_builder
from prowaps.MD.namelist import Placeholder, read_mdin
from prowaps.MD.protocols import Protocol, Step, read_protocol, save_protocol
from prowaps.testing import FakeExecutor


@pytest.fixture
def library(tmp_path, monkeypatch):
    from prowaps.MD import protocols

    root = tmp_path / "AMBER"
    shutil.copytree(protocols.ROOT, root)
    monkeypatch.setattr(protocols, "ROOT", root)
    return root


def select(builder, label):
    rows = builder.page.rows()
    choice = next(i for i, row in enumerate(rows) if row.text == label)
    current = builder.page.cursor
    builder.press(("<down>" * ((choice - current) % len(rows))) + "<enter>")
    assert builder.message_kind != "error", builder.message


def test_builder_save_and_immediately_run_production(library, tmp_path):
    builder = protocol_builder(keys="<enter><down><enter><enter>")
    assert "dt [ps]" in builder.page.title
    for _ in range(30):
        if builder.page.title == "Production variables":
            break
        builder.press("<enter>")
        assert builder.message_kind != "error", builder.message
    assert builder.page.title == "Production variables"
    assert not any("Schedule" in row.text for row in builder.page.rows())
    assert "Entered variables" not in builder.frame().plain()
    assert "0.02 ns/frame" in " ".join(builder.frame().plain())
    select(builder, "Edit step name")
    builder.press("sampling<enter>")
    select(builder, "Done")
    builder.press("Short<enter>Keyboard<space>production<enter>")
    assert builder.page.title == "Review AMBER inputs"
    filename = "prod_Short_01_sampling.in"
    select(builder, filename)
    select(builder, "Keyboard production")
    builder.press("Sampling<space>description<enter>")
    select(builder, "  dt=0.002,")
    assert builder.page.title.endswith("Ref p. 437")
    builder.press("0.001<enter>")
    assert builder.page.title == filename
    structural = next(i for i, row in enumerate(builder.page.rows()) if row.text == " &cntrl")
    builder.page.cursor = structural
    builder.press("<enter>")
    assert builder.message_kind == "error" and builder.page.title == filename
    builder.press("<backspace>")
    select(builder, "Save protocol")
    assert builder.written[0].name == filename
    text = builder.written[0].read_text(encoding="utf-8")
    assert "${nstlim}" in text
    assert builder.page.title == "Protocol 'Short' written."
    select(builder, "Close tab")
    assert not builder.running and builder.close_requested

    source = tmp_path / "protein.pdb"
    source.write_text(PDB)
    experiment = Experiment(tmp_path / "experiment", executor=FakeExecutor())
    experiment.tleap(source)
    created = experiment.runMD(production="Short", duration_ns=0.2)
    assert created == {"protein": [1]}
    sim = experiment.layout.system("protein").sim("sim01")
    title, values, _ = read_mdin((sim.dir / "prod.in").read_text())
    assert title == "Sampling description"
    assert values["nstlim"] == 200000


def test_copied_builtin_masks_and_production_reference_survive_edit(library, tmp_path):
    prep = read_protocol("preproduction", "RBrigour")
    assert isinstance(prep.steps[0].values["restraintmask"], Placeholder)
    assert prep.steps[-1].values["nstlim"] == 500000
    prep.name = "PrepCopy"
    save_protocol(prep)
    prod = read_protocol("production", "default")
    prod.name = "Restrained"
    prod.description = "Restrained production"
    prod.steps[0].values.update(ntr=1, restraint_wt=1.0, restraintmask=":1 & @CA")
    save_protocol(prod)

    class RecordingExecutor(FakeExecutor):
        def run(self, argv, **kwargs):
            self.commands.append(tuple(map(str, argv)))
            return super().run(argv, **kwargs)

    fake = RecordingExecutor()
    fake.commands = []
    source = tmp_path / "protein.pdb"
    source.write_text(PDB)
    experiment = Experiment(tmp_path / "experiment", executor=fake, ion1="K+", ion2="Cl-")
    experiment.tleap(source)
    experiment.runMD(preprod="PrepCopy", production="Restrained", duration_ns=0.2)
    md = [cmd for cmd in fake.commands if cmd[0] == "pmemd.cuda"]
    assert md[-1][md[-1].index("-c") + 1] == md[-1][md[-1].index("-ref") + 1]
    reference = md[-1][md[-1].index("-ref") + 1]
    sim = experiment.layout.system("protein").sim("sim01")
    assert "K+" in (sim.dir / "preprod_PrepCopy_01_min.in").read_text()
    _, copied_restraints, _ = read_mdin((sim.dir / "preprod_PrepCopy_08_md.in").read_text())
    assert "O5'" in copied_restraints["restraintmask"]

    updated = read_protocol("production", "Restrained")
    updated.steps[0].values.update(ntr=0, dt=0.001)
    save_protocol(updated, edit=True)
    for number in (1, 2):
        experiment.extend(subjects={"protein": [1]}, ns=0.2)
        cmd = [cmd for cmd in fake.commands if cmd[0] == "pmemd.cuda"][-1]
        assert cmd[cmd.index("-ref") + 1] == reference
        expected = "prod.rst7" if number == 1 else "ext1.rst7"
        assert cmd[cmd.index("-c") + 1].endswith(expected)
        _, values, _ = read_mdin((sim.dir / f"ext{number}.in").read_text())
        assert values["nstlim"] == 100000
        assert values["ntr"] == 1
    assert len(experiment.rmsd(sele="@CA", subjects={"protein": [1]})) > 0


def test_heating_and_reference_validation(library):
    values = {"dt": 0.002, "nstlim": 500, "ntt": 3, "temp0": 300, "ntwx": 100,
              "ntr": 1, "restraintmask": '@CA', "restraint_wt": 1}
    initial = Step("min", {"maxcyc": 10})
    heat = Step("md", values, "previous", (0, 300))
    protocol = Protocol("preproduction", [initial, heat], "Heating", "Heating")
    files = save_protocol(protocol)
    _, control, weights = read_mdin(files[1].read_text())
    assert control["nmropt"] == 1
    assert weights == [{"type": "TEMP0", "istep1": 0, "istep2": 500, "value1": 0, "value2": 300},
                       {"type": "END"}]
    protocol.steps.reverse()
    with pytest.raises(ValueError, match="previous step"):
        protocol.validate()

def test_shared_web_backend_and_reference_menu(library):
    from prowaps._builder.webapp import BuilderServer

    builder = protocol_builder("AMBER", keys="")
    server = BuilderServer(builder)
    try:
        processed = server.press("Enter", False)
        assert "Choose how to start" in processed["html"]
        select(builder, "Create new using existing as template")
        select(builder, "RBrigour")
        select(builder, "Step 4   Minimization")
        select(builder, "Edit")
        select(builder, "Reference   Input coordinate file")
        select(builder, "Edit")
        assert [row.text for row in builder.page.rows()] == [
            "Previous step (step 3 output)", "Input coordinate file", "Step 1 output", "Step 2 output",
        ]
    finally:
        server._httpd.server_close()


def test_audited_amber_surface_tension_and_advanced_prerequisites():
    from prowaps.MD.fields import FIELDS, required_fields, unavailable

    fields = FIELDS
    assert fields["csurften"].parse("3") == 3
    with pytest.raises(ValueError, match="listed values"):
        fields["csurften"].parse("4")
    with pytest.raises(ValueError, match="Maximum is 6"):
        fields["gti_add_sc"].parse("7")
    assert "alchemical" in unavailable("mbar_lambda", "preproduction")
    assert unavailable("gti_ele_gauss", "production") == "Documented for internal testing only"
    assert "pmemd.cuda" in unavailable("rmsd_strength", "production")

    values = {"dt": 0.002, "ntwx": 100, "ntb": 2, "ntp": 3}
    step = Step("md", values)
    protocol = Protocol("production", [step])
    assert "csurften" in required_fields("production", "md", values, False)
    with pytest.raises(ValueError, match="requires a surface tension interface"):
        protocol.validate()
    values.update(csurften=1, gamma_ten=0, ninterface=2)
    prompts = required_fields("production", "md", values, False)
    assert prompts.index("csurften") < prompts.index("gamma_ten") < prompts.index("ninterface")
    protocol.validate()
    values["ntp"] = 1
    with pytest.raises(ValueError, match="surface tension requires periodic MD"):
        protocol.validate()

def test_stochastic_pressure_scaling_requires_the_documented_barostat():
    values = {"dt": 0.002, "ntwx": 100, "ntb": 2, "ntp": 1, "barostat": 1, "baro_stochastic": 1}
    protocol = Protocol("production", [Step("md", values)])
    protocol.validate()
    values["barostat"] = 2
    with pytest.raises(ValueError, match="stochastic rescaling requires MD pressure scaling with barostat=1"):
        protocol.validate()


def test_audited_amber_midpoint_executable():
    from prowaps.MD.amber import _validate_mdin_engine

    mdin = "Midpoint test\n &cntrl midpoint=1 /\n"
    _validate_mdin_engine("pmemd.MPI", mdin)
    with pytest.raises(ValueError, match="requires pmemd.MPI"):
        _validate_mdin_engine("pmemd.cuda", mdin)


@pytest.mark.parametrize(("timestep", "option"), [("0.001", 2), ("0.002", 2), ("0.003", None)])
def test_bond_constraint_suggestion_follows_timestep(timestep, option):
    builder = protocol_builder("AMBER", keys=f"<down><enter><enter>{timestep}<enter>")
    assert builder.page.title.startswith("ntc ")
    rows = builder.page.rows()
    suggestions = [row.text for row in rows if "Suggested for dt" in row.text]
    if option is None:
        assert not suggestions
        assert "hydrogen mass repartitioning" in " ".join(" ".join(line[:46].split()) for line in builder.frame().plain())
    else:
        assert suggestions == [rows[builder.page.cursor].text]
        assert suggestions[0].startswith(f"{option} ")
        builder.press("<enter>")
        assert builder.step.values["ntc"] == option


def test_editing_only_a_ramp_requires_discard_confirmation(library):
    values = {"dt": 0.002, "nstlim": 500, "ntt": 3, "temp0": 300,
              "tempi": 0, "ntwx": 100, "ntr": 0}
    original = Protocol("preproduction", [Step("md", values, ramp=(50, 300))], "Heating", "Heating")
    save_protocol(original)
    builder = protocol_builder("AMBER", keys="<enter>")
    select(builder, "Edit existing")
    select(builder, "Heating")
    select(builder, "Step 1   MD / Heating ramp")
    select(builder, "Edit")
    select(builder, "Ramp start = 50 [K]")
    select(builder, "Edit")
    builder.press("100<enter><esc>")
    assert builder.page.title == "Discard step changes?"
    select(builder, "Back")
    assert builder.ramp_start == 100
    builder.press("<esc>")
    select(builder, "Discard")
    assert builder.draft.steps[0].ramp == (50, 300)
    assert read_protocol("preproduction", "Heating").steps[0].ramp == (50, 300)


@pytest.mark.parametrize("constraint", [1, 2])
def test_ntf_menu_bolds_the_matching_constraint(constraint):
    builder = protocol_builder("AMBER", keys="<down><enter><enter>0.001<enter>")
    builder.press("<up><enter>" if constraint == 1 else "<enter>")
    assert builder.page.field_name == "ntf"
    rows = builder.page.rows()
    assert len(rows) == 8
    matching = rows[constraint - 1]
    assert matching.bold
    assert f"[for ntc={constraint}]" in matching.text
    assert rows[builder.page.cursor] is matching
    assert not rows[2 - constraint].bold
    assert any(span.bold and span.text.startswith(f"{constraint} ") for line in builder.frame().lines for span in line)


def test_nstlim_starts_blank_and_previews_live_duration():
    builder = protocol_builder("AMBER", keys="<enter><enter><down><enter>0.002<enter>")
    assert builder.page.field_name == "nstlim"
    assert builder.page.default == ""
    assert "ps/step" not in " ".join(builder.frame().plain())
    builder.press("12500")
    frame = builder.frame().plain()
    assert any("12500" in line[:46] and "12,500 steps" in line[46:] for line in frame)
    assert "25 ps (0.025 ns)" in " ".join(frame)


def test_solvent_system_gates_implicit_options():
    prefix = "<down><enter><enter><enter><enter><enter>"
    explicit = protocol_builder("AMBER", keys=prefix)
    assert explicit.page.title.endswith("Solvent system   Ref p. 458")
    assert explicit.page.rows()[explicit.page.cursor].text == "Explicit"
    explicit.press("<enter><up><enter>")
    assert explicit.step.values["ntb"] == 0
    assert explicit.page.field_name != "igb"
    assert "saltcon" not in explicit._required()

    implicit = protocol_builder("AMBER", keys=prefix + "<down><enter>")
    assert implicit.page.field_name == "igb"
    assert implicit.step.values["ntb"] == 0
    assert not any(row.text.startswith("0 ") for row in implicit.page.rows())
    select(implicit, "5   GB OBC II")
    assert implicit.page.field_name == "saltcon"
    implicit.press("0.15<enter>")
    assert implicit.step.values["igb"] == 5
    assert implicit.step.values["saltcon"] == 0.15
    assert "ntb" not in implicit._required()
    assert "ntp" not in implicit._required()


def test_editing_solvent_replaces_inherited_pressure_and_disabled_gb(library):
    production = read_protocol("production", "default")
    production.name = "ChangeSolvent"
    production.description = "Change the solvent model"
    production.steps[0].values["igb"] = 0
    save_protocol(production)

    builder = protocol_builder("AMBER", keys="<down><enter>")
    select(builder, "Edit existing")
    select(builder, "ChangeSolvent")
    select(builder, "Solvent system   Explicit")
    select(builder, "Edit")
    select(builder, "Implicit")
    assert builder.page.title == "Clear dependent values?"
    builder.press("<down><enter>")
    assert builder.page.field_name == "igb"
    assert builder.step.values["ntb"] == 0
    assert "ntp" not in builder.step.values
    assert "igb" not in builder.step.values


def test_moving_a_referenced_step_preserves_its_identity_in_the_editor(library):
    initial = Step("min", {"maxcyc": 10})
    target = Step("min", {"maxcyc": 20})
    restrained = Step("min", {"maxcyc": 30, "ntr": 1, "restraint_wt": 1, "restraintmask": "@CA"},
                      reference=target.id)
    save_protocol(Protocol("preproduction", [initial, target, restrained], "FixedReference", "Fixed reference"))

    builder = protocol_builder("AMBER", keys="<enter>")
    select(builder, "Edit existing")
    select(builder, "FixedReference")
    select(builder, "Step 2   Minimization")
    select(builder, "Move")
    builder.press("<up><enter>")
    assert builder.draft.steps[0].id == target.id

    select(builder, "Step 3   Minimization")
    select(builder, "Edit")
    select(builder, "Reference   Step 1 output")
    select(builder, "Edit")
    assert builder.page.rows()[builder.page.cursor].text == "Step 1 output"
    builder.press("<enter>")
    select(builder, "Done")
    select(builder, "Done")
    builder.press("<enter>")
    select(builder, "Save protocol")
    saved = read_protocol("preproduction", "FixedReference")
    assert saved.steps[0].id == target.id
    assert saved.steps[2].reference == target.id


def test_approved_timestep_and_solvent_examples_display_in_the_builder():
    builder = protocol_builder("AMBER", keys="<down><enter><enter>")
    assert builder.page.field_name == "dt"
    left = " ".join(line[:46].strip() for line in builder.frame().plain())
    assert "Example: Up to 0.001 ps" in left

    builder.press("<enter><enter><enter><down><enter>")
    select(builder, "5   GB OBC II")
    assert builder.page.field_name == "saltcon"
    left = " ".join(line[:46].strip() for line in builder.frame().plain())
    assert "0.15 mol/L" in left


def test_numeric_editors_start_blank_and_filter_letters():
    builder = protocol_builder("AMBER", keys="<enter><enter><down><enter>")
    assert builder.page.field_name == "dt" and builder.page.text == ""
    builder.press("abc0.001x")
    assert builder.page.text == "0.001"
    assert "Enter accepts the displayed value" not in builder.frame().plain()
    builder.press("<enter>")
    assert builder.page.field_name == "nstlim" and builder.page.text == ""
    builder.press("1x2.5<backspace>")
    assert builder.page.text == "12"
    builder.press("<backspace><backspace><backspace>")
    assert builder.page.field_name == "dt"


def test_new_step_name_moves_with_step_and_files_keep_individual_descriptions(library):
    from prowaps.MD.protocols import preproduction_stages

    save_protocol(Protocol("preproduction", [Step("min", {"maxcyc": 10})], "Prep", "Shared title"))
    builder = protocol_builder("AMBER", keys="<enter>")
    select(builder, "Edit existing")
    assert {"Prep", "RBsimple", "RBrigour"} <= {row.text for row in builder.page.rows()}
    select(builder, "Prep")
    select(builder, "Add step")
    select(builder, "Use previous step as template")
    select(builder, "Done")
    assert builder.page.default == "min"
    builder.press("relax<enter><up>")
    assert builder.page.rows()[builder.page.cursor].text == "Step 1   relax"
    builder.press("<enter>")
    select(builder, "Step 1   relax")
    select(builder, "Edit")
    select(builder, "Edit step name")
    builder.press("relaxWater<enter>")
    select(builder, "Done")
    select(builder, "Done")
    builder.press("<enter>")
    select(builder, "preprod_Prep_01_relaxWater.in")
    select(builder, "Shared title")
    builder.press("Relax<space>water<enter><backspace>")
    select(builder, "Save protocol")
    reloaded = read_protocol("preproduction", "Prep")
    assert reloaded.steps[0].filename_label == "relaxWater"
    assert [read_mdin(text)[0] for text in reloaded.inputs().values()] == ["Relax water", "Shared title"]
    assert [stage.template for stage in preproduction_stages("Prep")] == list(reloaded.inputs())
    select(builder, "Make another protocol")
    assert builder.page.title == "Choose protocol type"
    assert len(builder.written) == 3


def test_ramp_start_help_ends_with_the_previous_temperature(library):
    previous = Step("md", {"dt": 0.002, "nstlim": 10, "ntt": 3, "temp0": 280})
    ramp = Step("md", {"dt": 0.002, "nstlim": 10, "ntt": 3, "temp0": 300}, ramp=(280, 300))
    save_protocol(Protocol("preproduction", [previous, ramp], "Ramp", "Heating"))
    builder = protocol_builder("AMBER", keys="<enter>")
    select(builder, "Edit existing")
    select(builder, "Ramp")
    select(builder, "Step 2   MD / Heating ramp")
    select(builder, "Edit")
    select(builder, "Ramp start = 280 [K]")
    select(builder, "Edit")
    help_lines = " ".join(line[:46].strip() for line in builder.frame().plain())
    assert "Previous step temperature: 280 K (step 1 target)." in help_lines

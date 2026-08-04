import pytest

from vla_sim.language import LanguageError, parse_instruction, supported_instructions


@pytest.mark.parametrize(
    ("text", "cube", "box"),
    [
        ("抓起红色方块，放入蓝色盒子里", "red_cube", "blue_box"),
        ("把绿色积木放到黄色容器", "green_cube", "yellow_box"),
        (
            "pick up the red block and place it in the yellow bin",
            "red_cube",
            "yellow_box",
        ),
    ],
)
def test_instruction_selects_scene_entities(text, cube, box):
    task = parse_instruction(text)
    assert (task.object_id, task.target_id) == (cube, box)


@pytest.mark.parametrize(
    "text", ["抓紫色方块", "把方块放进盒子", "move the red block to the red bin"]
)
def test_invalid_instruction_is_rejected(text):
    with pytest.raises(LanguageError):
        parse_instruction(text)


def test_every_declared_paraphrase_maps_to_its_task():
    for task_id, paraphrases in supported_instructions().items():
        assert len(paraphrases) >= 3
        for instruction in paraphrases:
            assert parse_instruction(instruction).task_id == task_id

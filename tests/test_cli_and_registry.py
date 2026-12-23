# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU contract tests for hyperflare-ampere-ada-recipes."""

import sys

import pytest
from ignition.declaration import Recipe

from hyperflare_ampere_ada_recipes import cli, components, parameters, recipes as recipe_registry


def test_offline_imports_do_not_load_torch():
    assert "torch" not in sys.modules
    assert parameters.ParameterGroup is not None
    assert components.AMPERE_ADA_CAPABILITIES == ((8, 0), (8, 6), (8, 9))


def test_recipe_registry_contract():
    registered = recipe_registry.recipes()
    assert isinstance(registered, tuple)
    assert all(isinstance(recipe, Recipe) for recipe in registered)

    registered_aliases = recipe_registry.aliases()
    assert isinstance(registered_aliases, tuple)
    assert all(isinstance(alias, str) for alias in registered_aliases)


@pytest.mark.parametrize("argv", [["--help"], ["export", "--help"]])
def test_cli_help_runs_offline(argv, capsys):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(argv)
    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert "ignition-ampere-ada" in captured.out

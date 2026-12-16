Writing documentation
=====================

These pages are generated from docstrings, so documenting a function means
writing its docstring. Sphinx reads `NumPy-style docstrings
<https://numpydoc.readthedocs.io/en/latest/format.html>`_ through its
Napoleon extension.

Every public function needs at least
-------------------------------------

* a **short summary** on the first line,
* a **Parameters** section (or a line saying it takes none),
* a **Returns** section (or a line saying it returns ``None``).

Useful optional sections are **Raises**, **Notes** (method, assumptions,
formulas), **References** (papers and data sources) and **Examples**.

.. code-block:: python

   def my_metric(df, plan, dem="dem", rep="rep"):
       """
       One-line summary of what the metric measures.

       Parameters
       ----------
       df : pandas.DataFrame
           One row per precinct.
       plan : str
           Name of the plan column.
       dem, rep : str, optional
           Names of the vote columns. Default to ``dem`` and ``rep``.

       Returns
       -------
       float
           The score for the plan.

       Raises
       ------
       ValueError
           If a vote column is missing.
       """

Section underlines must be at least as long as the heading. Functions whose
names start with an underscore are private and do not appear in the docs.

Adding a module to the docs
---------------------------

The API pages (``modules.rst`` and the ``redistricting*.rst`` files) are
written by ``sphinx-apidoc``, as in the course Sphinx workshop. After adding a
module, run this from the ``docs`` folder to regenerate them:

.. code-block:: sh

   sphinx-apidoc -f --separate -o . ../redistricting --implicit-namespaces ../redistricting/pa_redistricting_partisan_metrics/tests ../redistricting/metrics_gui/metrics_dialog_ui.py ../redistricting/metrics_gui/main_window_ui.py

What the parts of the command do:

* ``-f -o .`` writes the pages into the current (``docs``) folder, replacing
  the old ones.
* ``--separate`` gives each module its own page.
* ``../redistricting`` is the package to document.
* ``--implicit-namespaces`` includes folders that have no ``__init__.py``.
  Without it, ``sphinx-apidoc`` skips ``DEA``, ``metrics_gui`` and
  ``pa_redistricting_partisan_metrics``, and their modules get no pages.
* Every path after that is **skipped**: the tests in
  ``pa_redistricting_partisan_metrics/tests``, and the two ``*_ui.py`` files
  that Qt Designer generates from the ``.ui`` layouts. Neither is code that
  people call, so neither belongs in the API reference.

Then run ``make html`` and check the build output for warnings before opening a
pull request.

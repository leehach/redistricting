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

   sphinx-apidoc -f -o . ../redistricting --implicit-namespaces ../redistricting/pa_redistricting_partisan_metrics ../redistricting/DEA ../redistricting/metrics_gui/metrics_dialog_ui.py ../redistricting/metrics_gui/main_window_ui.py

``--implicit-namespaces`` picks up ``metrics_gui``, which has no
``__init__.py``. The paths after the package are left out: the
``pa_redistricting_partisan_metrics`` subproject and its tests, the DEA solver
scripts, and the layout code generated from the Qt Designer ``.ui`` files.

Then run ``make html`` and check the build output for warnings before opening a
pull request.

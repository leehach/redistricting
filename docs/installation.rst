Installation
============

Create the conda environment
----------------------------

From the folder that holds ``environment.yml``:

.. code-block:: sh

   conda env create -f environment.yml
   conda activate redistricting

Install the package
-------------------

Install the package in editable mode, so changes to the code are picked up
without reinstalling:

.. code-block:: sh

   pip install -e .

Chart and GUI libraries
-----------------------

The metrics GUI, the seats-votes chart and the Qt DEA explorer need PyQt5 and
pyqtgraph, which ``environment.yml`` installs. An environment created before
they were added can update with:

.. code-block:: sh

   conda env update -f environment.yml

The metric calculations themselves only need pandas and numpy.

Run the app
-----------

.. code-block:: sh

   cd redistricting/metrics_gui
   python app.py

``app.py`` opens the main window, where you import plans and data and run the
metrics, the DEA frontier and the seats-votes curve. ``python main.py`` opens
only the metrics dialog. ``redistricting/metrics_gui/README.md`` describes each
window.

Run the tests
-------------

.. code-block:: sh

   python -m pytest

Tests that need Qt are skipped when PyQt5 is not installed. Tests that use
real Pennsylvania data download it once and are skipped when offline.

Build these docs
----------------

The docs need Sphinx, the Read the Docs theme and ``myst-parser``, which
lets Sphinx read the README for the :doc:`user_guide`. ``environment.yml``
installs all three. The class ``gus8066`` environment has Sphinx and the theme,
so there only ``myst-parser`` is missing:

.. code-block:: sh

   conda install -c conda-forge myst-parser

Then, from the ``docs`` folder:

.. code-block:: sh

   make html

Open ``docs/_build/html/index.html`` in a browser. ``make clean`` removes the
built pages, which are not committed. The API pages are written by
``sphinx-apidoc``; see :doc:`writing_docs` for when to rerun it.

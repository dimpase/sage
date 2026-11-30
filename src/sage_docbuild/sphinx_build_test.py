"""Exercise source generation and Sphinx's parallel, incremental build path."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip('sphinx')
pytest.importorskip('sage_docbuild')

from sage_docbuild.ext.sphinx_build import GENERATED, prepare_reference


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')


def fixture(tmp_path):
    source = tmp_path / 'source with spaces'
    modules = tmp_path / 'modules'
    root = Path(__file__).resolve().parents[1]
    write(source / 'conf.py', f'''
import sys
# Keep installed Sage and its generated sage.config ahead of the checkout.
sys.path.append({str(root)!r})
import sage_docbuild
sage_docbuild.__path__.append({str(modules)!r})
extensions = ['sphinx.ext.autodoc', 'sage_docbuild.ext.sphinx_build',
              'sage_docbuild.ext.bibtex']
project = 'Direct Sphinx fixture'
html_theme = 'basic'
bibtex_bibfiles = ['references.bib']
bibtex_default_style = 'sage'
bibtex_cite_id = '{{key}}'
sage_bibtex_auto_bibliography = False
''')
    write(source / 'references.bib', '''@misc{Example,
    author = {Example, Alice}, title = {A shared reference}, year = {2026}
}
''')
    write(source / 'index.rst', '''Documentation
=============

.. toctree::

   reference/index
''')
    write(source / 'reference/index.rst', 'Reference\n=========\n')
    for name, title in [('alpha', 'First section'), ('beta', 'Second section')]:
        write(source / f'reference/{name}/index.rst', f'''{title}
{'=' * len(title)}

.. toctree::

   sage_docbuild/fixture_{name}
''')
    write(modules / 'fixture_alpha.py', '''"""Alpha module.

See :func:`sage_docbuild.fixture_beta.target` and [Example]_.
"""

def caller():
    """The original documentation."""
''')
    write(modules / 'fixture_beta.py', '''"""Beta module.

See :func:`sage_docbuild.fixture_alpha.caller` and :cite:p:`Example`.
"""

def target():
    """The cross-reference target."""
''')
    write(source / 'reference/references/index.rst', '''References
==========

.. bibliography::
   :all:
''')
    return source, modules


def sphinx(source, output, jobs=2, builder='html', returncode=0):
    result = subprocess.run(
        [sys.executable, '-m', 'sphinx', '-b', builder, '-j', str(jobs),
         '-W', '--keep-going', str(source), str(output)],
        text=True, capture_output=True, check=False,
        env={**os.environ, 'PYTHONNOUSERSITE': '1'},
    )
    assert result.returncode == returncode, result.stdout + result.stderr
    return result.stdout + result.stderr


@pytest.mark.parametrize('jobs', [1, 2])
def test_plot_assumptions_follow_the_plot_context(tmp_path, monkeypatch, jobs):
    pytest.importorskip('matplotlib.sphinxext.plot_directive')
    source = tmp_path / 'source'
    output = tmp_path / 'html'
    root = Path(__file__).resolve().parents[1]
    write(source / 'conf.py', f'''
import sys
sys.path.append({str(root)!r})
import sage.all
from sage_docbuild.conf import plot_pre_code
extensions = ['matplotlib.sphinxext.plot_directive']
project = 'Independent Sage plots'
html_theme = 'basic'
plot_formats = ['png']
''')
    write(source / 'index.rst', '''Independent plots
=================

Creating manifold coordinates leaves global symbolic assumptions.

.. plot::

   E = EuclideanSpace(2, symbols='leaked_x leaked_y')
   assert assumptions()
   sphinx_plot(plot(lambda t: t, (0, 1)))

A separate plot must get a fresh assumption state as well as a fresh namespace.

.. plot::

   assert not assumptions()
   T = TropicalSemiring(QQ)
   R = PolynomialRing(T, names=('a', 'b'))
   a, b = R.gens()
   p = R(3)*a*b + a + R(-1)*b
   sphinx_plot(p.tropical_variety().plot())

Explicitly shared contexts retain their assumptions.

.. plot::
   :context:

   from matplotlib import pyplot as plt
   c = var('context_variable')
   assume(c > 0)
   sphinx_plot(plot(lambda t: t*t, (0, 1)))

.. plot::
   :context:

   assert assumptions() and bool(c > 0)
   plt.close('all')
   sphinx_plot(plot(lambda t: t*t*t, (0, 1)))

Resetting the context resets assumptions too.

.. plot::
   :context: reset

   assert not assumptions()
   sphinx_plot(plot(lambda t: 1-t, (0, 1)))
''')
    monkeypatch.chdir(source)
    sphinx(source, output, jobs=jobs)
    assert len(list((output / '_images').glob('*.png'))) == 5


def test_clean_parallel_and_incremental_build(tmp_path):
    source, modules = fixture(tmp_path)
    output = tmp_path / 'parallel html'
    assert not list(source.glob('reference/*/sage_docbuild/*.rst'))
    sphinx(source, output)
    alpha_path = 'reference/alpha/sage_docbuild/fixture_alpha.html'
    beta_path = 'reference/beta/sage_docbuild/fixture_beta.html'
    alpha = (output / alpha_path).read_text()
    beta = (output / beta_path).read_text()
    assert '../../beta/sage_docbuild/fixture_beta.html#sage_docbuild.fixture_beta.target' in alpha
    assert '../../alpha/sage_docbuild/fixture_alpha.html#sage_docbuild.fixture_alpha.caller' in beta
    assert '../../references/index.html#example' in alpha
    assert '../../references/index.html#example' in beta
    assert (output / 'objects.inv').is_file()
    assert (output / 'searchindex.js').is_file()
    assert not list(source.rglob('citations.pickle'))
    assert not list(output.rglob('inventory'))

    generated = list(source.glob('reference/*/sage_docbuild/*.rst'))
    mtimes = {path: path.stat().st_mtime_ns for path in generated}
    assert 'no targets are out of date' in sphinx(source, output)
    assert mtimes == {path: path.stat().st_mtime_ns for path in generated}

    write(modules / 'fixture_alpha.py', (modules / 'fixture_alpha.py').read_text().replace(
        'The original documentation.', 'The edited module documentation.'))
    sphinx(source, output)
    assert 'The edited module documentation.' in (output / alpha_path).read_text()

    bibliography = source / 'references.bib'
    write(bibliography, bibliography.read_text().replace('A shared reference', 'An updated reference'))
    sphinx(source, output)
    assert 'An updated reference' in (output / 'reference/references/index.html').read_text()

    serial = tmp_path / 'serial html'
    sphinx(source, serial, jobs=1)
    assert (output / 'objects.inv').read_bytes() == (serial / 'objects.inv').read_bytes()
    def search_index(directory):
        data = (directory / 'searchindex.js').read_text()
        index = json.loads(data.removeprefix('Search.setIndex(').removesuffix(')'))
        # Sphinx retains empty term buckets after an incremental edit.  They
        # have no search hits, and a clean build does not create them.
        for key in ('terms', 'titleterms'):
            index[key] = {term: hits for term, hits in index[key].items() if hits != []}
        return index

    assert search_index(output) == search_index(serial)


def test_generator_removes_only_owned_pages(tmp_path, monkeypatch):
    import sage_docbuild
    source, modules = fixture(tmp_path)
    monkeypatch.setattr(sage_docbuild, '__path__', [*sage_docbuild.__path__, str(modules)])
    reference = source / 'reference'
    prepare_reference(reference)
    generated = reference / 'alpha/sage_docbuild/fixture_alpha.rst'
    assert generated.read_text().startswith(GENERATED)
    manual = reference / 'alpha/sage_docbuild/handwritten.rst'
    write(manual, 'Handwritten\n===========\n')
    write(reference / 'alpha/index.rst', 'First section\n=============\n')
    prepare_reference(reference)
    assert not generated.exists()
    assert manual.read_text() == 'Handwritten\n===========\n'


@pytest.mark.parametrize('jobs', [1, 2])
def test_single_contents_tree(tmp_path, jobs):
    pytest.importorskip('furo')
    source, _ = fixture(tmp_path)
    templates = Path(__file__).resolve().parents[1] / 'doc/common/templates-furo'
    for name in ['sage-contents.html', 'sidebar/contents.html']:
        write(source / 'templates' / name, (templates / name).read_text())
    calls = tmp_path / 'toctree-calls.txt'
    conf = source / 'conf.py'
    write(conf, conf.read_text() + f'''
html_theme = 'furo'
templates_path = ['templates']
html_additional_pages = {{'contents': 'sage-contents.html'}}
html_sidebars = {{'**': ['sidebar/contents.html']}}
def track_toctree(app, pagename, templatename, context, doctree):
    original = context['toctree']
    def toctree(**options):
        with open({str(calls)!r}, 'a') as stream:
            stream.write(pagename + '\\n')
        return original(**options)
    context['toctree'] = toctree
def setup(app):
    app.add_config_value('sage_docbuild_unified', True, 'env')
    app.connect('html-page-context', track_toctree, priority=100)
''')
    output = tmp_path / 'html'
    sphinx(source, output, jobs=jobs)
    assert calls.read_text().splitlines() == ['contents']
    contents = (output / 'contents.html').read_text()
    assert 'reference/alpha/sage_docbuild/fixture_alpha.html' in contents
    assert 'reference/beta/sage_docbuild/fixture_beta.html' in contents
    alpha = (output / 'reference/alpha/sage_docbuild/fixture_alpha.html').read_text()
    assert 'href="../../../contents.html"' in alpha
    assert '../../beta/sage_docbuild/fixture_beta.html#sage_docbuild.fixture_beta.target' in alpha
    assert 'toctree-checkbox' not in alpha

    # Sphinx regenerates additional pages on incremental builds, so the one
    # contents tree must pick up additions without rewriting every sidebar.
    write(source / 'reference/alpha/extra.rst', 'New document\n============\n')
    index = source / 'reference/alpha/index.rst'
    write(index, index.read_text() + '\n   extra\n')
    calls.unlink()
    sphinx(source, output, jobs=jobs)
    assert calls.read_text().splitlines() == ['contents']
    assert 'reference/alpha/extra.html' in (output / 'contents.html').read_text()


def test_meson_entrypoint_keeps_installed_sage_first(tmp_path):
    pytest.importorskip('sage.config')
    launcher = Path(__file__).resolve().parents[1] / 'build-sphinx.py'
    if not launcher.is_file():
        pytest.skip('requires the source checkout')
    checkout = tmp_path / 'checkout'
    write(checkout / 'sage/__init__.py', "raise RuntimeError('source Sage shadows installed Sage')\n")
    shutil.copy2(launcher, checkout / 'build-sphinx.py')
    source, _ = fixture(tmp_path)
    conf = source / 'conf.py'
    write(conf, conf.read_text() + '\nimport sage.config\n')
    result = subprocess.run(
        [sys.executable, str(checkout / 'build-sphinx.py'), '-W', '--keep-going',
         '-b', 'html', '-j', '2', str(source), str(tmp_path / 'html')],
        capture_output=True, text=True, check=False,
        env={**os.environ, 'PYTHONNOUSERSITE': '1'},
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_split_reference_links_to_thematic_inventory(tmp_path):
    pytest.importorskip('sage.config')
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / 'sources'
    output = tmp_path / 'output'
    tutorial = source / 'en/thematic_tutorials'
    write(tutorial / 'conf.py', "project = 'Thematic tutorials'\n")
    write(tutorial / 'index.rst', '''.. _tutorial-implementing-algebraic-structures:

Implementing Algebraic Structures
=================================
''')
    tutorial_html = output / 'html/en/thematic_tutorials'
    sphinx(tutorial, tutorial_html)
    inventory = output / 'inventory/en/thematic_tutorials'
    inventory.mkdir(parents=True)
    shutil.copy2(tutorial_html / 'objects.inv', inventory / 'objects.inv')
    (output / 'inventory/en/reference').mkdir()
    reference = source / 'en/reference/example'
    write(reference / 'conf.py', f'''import os
import sys
os.environ['SAGE_DOC_SRC'] = {str(source)!r}
os.environ['SAGE_DOC'] = {str(output)!r}
sys.path.append({str(root)!r})
import sage_docbuild.ext.crossrefs as crossrefs
crossrefs._intersphinx_targets = {{}}
extensions = ['sage_docbuild.ext.crossrefs']
project = 'Split reference'
def setup(app):
    app.add_config_value('multidoc_first_pass', 0, 'env')
''')
    write(reference / 'index.rst', '''Reference
=========

See :ref:`tutorial-implementing-algebraic-structures`.
''')
    reference_html = output / 'html/en/reference/example'
    sphinx(reference, reference_html)
    assert ('../../thematic_tutorials/index.html#tutorial-implementing-algebraic-structures'
            in (reference_html / 'index.html').read_text())


@pytest.mark.parametrize('kind', ['rst', 'include', 'docstring', 'import'])
def test_failed_build_reuses_unaffected_pages(tmp_path, kind):
    source, modules = fixture(tmp_path)
    output = tmp_path / 'html'
    if kind == 'import':
        # Source preparation fails before reading documents if an import is
        # broken.  A previous build and its cross-references must survive.
        sphinx(source, output)
        cached = {path: path.stat().st_mtime_ns
                  for path in output.rglob('*') if path.is_file()}
    page = source / 'reference/alpha/index.rst'
    if kind == 'include':
        write(page, page.read_text() + '\n.. include:: details.txt\n')
        broken = page.with_name('details.txt')
        write(broken, '.. nonexistent-directive::\n')
    elif kind == 'docstring':
        broken = modules / 'fixture_alpha.py'
        write(broken, broken.read_text().replace(
            'The original documentation.', '.. nonexistent-directive::'))
    elif kind == 'import':
        broken = modules / 'fixture_alpha.py'
        write(broken, broken.read_text() + "\nraise RuntimeError('broken import for recovery test')\n")
    else:
        broken = page
        write(broken, broken.read_text() + '\n.. nonexistent-directive::\n')

    log = sphinx(source, output, returncode=2 if kind == 'import' else 1)
    if kind == 'import':
        assert 'broken import for recovery test' in log
        assert cached == {path: path.stat().st_mtime_ns for path in cached}
        repaired_source = broken.read_text().replace(
            "raise RuntimeError('broken import for recovery test')", '').replace(
            'The original documentation.', 'The repaired documentation.')
    else:
        assert 'Unknown directive type "nonexistent-directive"' in log
        repaired_source = broken.read_text().replace(
            '.. nonexistent-directive::', 'The repaired documentation.')
    unaffected = [
        output / 'reference/beta/sage_docbuild/fixture_beta.html',
        output / '.doctrees/reference/beta/sage_docbuild/fixture_beta.doctree',
    ]
    mtimes = {path: path.stat().st_mtime_ns for path in unaffected}
    write(broken, repaired_source)
    sphinx(source, output)
    repaired = (output / 'reference/alpha/sage_docbuild/fixture_alpha.html'
                if kind in {'docstring', 'import'} else output / 'reference/alpha/index.html')
    assert 'The repaired documentation.' in repaired.read_text()
    assert mtimes == {path: path.stat().st_mtime_ns for path in unaffected}
    if kind == 'import':
        assert ('../../alpha/sage_docbuild/fixture_alpha.html#sage_docbuild.fixture_alpha.caller'
                in unaffected[0].read_text())


def test_bibliography_dependency_preserves_uncited_pages(tmp_path):
    source, _ = fixture(tmp_path)
    index = source / 'index.rst'
    write(index, index.read_text() + '   uncited\n')
    write(source / 'uncited.rst', 'Unrelated page\n==============\n\nNo citations here.\n')
    output = tmp_path / 'html'
    sphinx(source, output)
    unrelated = output / 'uncited.html'
    before = unrelated.stat().st_mtime_ns
    citing = [output / f'reference/{name}/sage_docbuild/fixture_{name}.html'
              for name in ('alpha', 'beta')]
    mtimes = {path: path.stat().st_mtime_ns for path in citing}
    bibliography = source / 'references.bib'
    write(bibliography, bibliography.read_text().replace('A shared reference', 'A corrected reference'))
    sphinx(source, output)
    assert 'A corrected reference' in (output / 'reference/references/index.html').read_text()
    assert all(path.stat().st_mtime_ns != mtime for path, mtime in mtimes.items())
    assert unrelated.stat().st_mtime_ns == before


@pytest.mark.parametrize('citation', ['[NewEntry]_', ':cite:p:`NewEntry`'])
def test_missing_citation_recovers_from_bibliography_edit(tmp_path, citation):
    source, _ = fixture(tmp_path)
    index = source / 'index.rst'
    write(index, index.read_text() + '   needs_entry\n   uncited\n')
    write(source / 'needs_entry.rst', f'A missing reference\n===================\n\nSee {citation}.\n')
    write(source / 'uncited.rst', 'Unrelated page\n==============\n\nNo citations here.\n')
    output = tmp_path / 'html'
    assert 'NewEntry' in sphinx(source, output, returncode=1)
    unrelated = output / 'uncited.html'
    before = unrelated.stat().st_mtime_ns
    bibliography = source / 'references.bib'
    write(bibliography, bibliography.read_text() + '''
@misc{NewEntry, author = {Example, Alice}, title = {The missing reference}, year = {2026}}
''')
    sphinx(source, output)
    assert 'reference/references/index.html#newentry' in (output / 'needs_entry.html').read_text()
    assert 'The missing reference' in (output / 'reference/references/index.html').read_text()
    assert unrelated.stat().st_mtime_ns == before


def test_shared_module_and_footer(tmp_path):
    source, modules = fixture(tmp_path)
    write(source / 'reference/footer.txt', '''Indices
=======

* `Index <../genindex.html>`_
* `Module Index <../py-modindex.html>`_
* `Search Page <../search.html>`_
''')
    beta = source / 'reference/beta/index.rst'
    write(beta, beta.read_text() + '''
   sage_docbuild/fixture_alpha

.. include:: ../footer.txt
''')
    output = tmp_path / 'html'
    sphinx(source, output)
    page = (output / 'reference/beta/index.html').read_text()
    for name in ('genindex', 'py-modindex', 'search'):
        assert f'../../{name}.html' in page
    alias = (output / 'reference/beta/sage_docbuild/fixture_alpha.html').read_text()
    assert '../../alpha/sage_docbuild/fixture_alpha.html' in alias
    assert 'The original documentation.' not in alias

    # The same generated pages still work in an independent manual, without
    # the unified extension, even after a unified build has prepared them.
    standalone = tmp_path / 'standalone'
    shutil.copytree(source / 'reference/beta', standalone)
    shutil.copyfile(source / 'references.bib', standalone / 'references.bib')
    write(standalone / 'conf.py', (source / 'conf.py').read_text().replace(
        "'sage_docbuild.ext.sphinx_build',", ''))
    write(standalone / 'index.rst', beta.read_text().replace(
        '.. include:: ../footer.txt', '.. bibliography::\n   :all:'))
    standalone_output = tmp_path / 'standalone html'
    sphinx(standalone, standalone_output)
    assert 'The original documentation.' in (
        standalone_output / 'sage_docbuild/fixture_alpha.html').read_text()


def test_cython_module_title(tmp_path):
    pytest.importorskip('sage.rings.integer')
    reference = tmp_path / 'reference'
    write(reference / 'integers/index.rst', '''Integers
========

.. toctree::

   sage/rings/integer
''')
    prepare_reference(reference)
    source = (reference / 'integers/sage/rings/integer.rst').read_text()
    assert r'Elements of the ring `\ZZ` of integers' in source
    assert '\nFile: ' not in source


def test_type_parameter_does_not_link_to_another_module(tmp_path):
    pytest.importorskip('sage.env')
    source, modules = fixture(tmp_path)
    conf = source / 'conf.py'
    write(conf, conf.read_text() + "\nextensions.append('sage_docbuild.ext.crossrefs')\n")
    write(modules / 'fixture_alpha.py', '''"""Generic function.

An ordinary link to :class:`sage_docbuild.fixture_beta.F` still works.
"""

def identity[F](value: F) -> F:
    """Return the value."""
    return value
''')
    write(modules / 'fixture_beta.py', '''"""Unrelated class."""

class F:
    """An unrelated object with the same short name."""
''')
    output = tmp_path / 'html'
    sphinx(source, output)
    page = (output / 'reference/alpha/sage_docbuild/fixture_alpha.html').read_text()
    assert page.count('fixture_beta.html#sage_docbuild.fixture_beta.F') == 1


def test_generator_root_through_editable_package_symlink(tmp_path, monkeypatch):
    sage_env = pytest.importorskip('sage.env')
    from sage_docbuild import __main__ as docbuild

    checkout = tmp_path / 'checkout'
    main = checkout / 'src/sage_docbuild/__main__.py'
    write(main, '')
    write(checkout / 'tools/bootstrap-docs.py', '')
    package = tmp_path / 'editable package'
    package.symlink_to(main.parent, target_is_directory=True)
    monkeypatch.setattr(docbuild, '__file__', str(package / '__main__.py'))
    monkeypatch.setattr(sage_env, 'SAGE_ROOT', None)
    assert docbuild.sage_root_for(tmp_path / 'separate build/src/doc') == checkout


def test_inherited_generic_constructor_keeps_qualified_annotations(tmp_path):
    pytest.importorskip('sage.env')
    source, modules = fixture(tmp_path)
    conf = source / 'conf.py'
    write(conf, conf.read_text().replace('sphinx.ext.autodoc', 'sage_docbuild.ext.sage_autodoc')
          + "\nextensions.append('sage_docbuild.ext.crossrefs')\n")
    write(modules / 'fixture_alpha.py', '''from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from sage_docbuild.fixture_types import Ring

class Generic[T]:
    """A generic class with a deferred annotation."""
    def __init__(self, value: T, ring: Ring | None = None):
        """Initialize the object."""

class Child(Generic[int]):
    """A class inheriting its generic constructor."""
''')
    write(modules / 'fixture_beta.py', '''"""Unrelated names."""
class Ring:
    """An unrelated ring."""
''')
    write(modules / 'fixture_types.py', '''"""Deferred types."""
class Ring:
    """The intended ring."""
''')
    write(source / 'reference/types/index.rst', '''Types
=====

.. toctree::

   sage_docbuild/fixture_types
''')
    output = tmp_path / 'html'
    sphinx(source, output)
    page = (output / 'reference/alpha/sage_docbuild/fixture_alpha.html').read_text()
    assert page.count('fixture_types.html#sage_docbuild.fixture_types.Ring') >= 2
    assert 'fixture_beta.html#sage_docbuild.fixture_beta.Ring' not in page


def test_catalogue_and_local_bibliography_keep_missing_citation_warnings(tmp_path):
    source, modules = fixture(tmp_path)
    conf = source / 'conf.py'
    write(conf, conf.read_text() + "\nsuppress_warnings = ['bibtex.duplicate_citation']\n")
    local = source / 'reference/alpha/index.rst'
    write(local, local.read_text() + '''
.. bibliography::
   :filter: False

   Example
''')
    output = tmp_path / 'html'
    sphinx(source, output)
    assert 'A shared reference' in (output / 'reference/alpha/index.html').read_text()
    assert 'A shared reference' in (output / 'reference/references/index.html').read_text()
    write(local, local.read_text() + '\nA broken reference: [MissingEntry]_.\n')
    log = sphinx(source, output, returncode=1)
    assert 'citation not found: MissingEntry' in log


@pytest.mark.parametrize('mode', ['missing', 'installed', 'cdn'])
def test_mathjax_assets_are_portable(tmp_path, monkeypatch, mode):
    pytest.importorskip('sage.env')
    config = Path(__file__).resolve().parents[1] / 'doc/en/conf.py'
    if not config.is_file():
        pytest.skip('requires the documentation source checkout')
    mathjax = tmp_path / 'mathjax'
    if mode != 'missing':
        write(mathjax / 'tex-chtml.js', '// MathJax fixture\n')
        write(mathjax / 'output/chtml/fonts/test.woff', 'font fixture\n')
    monkeypatch.setenv('MATHJAX_DIR', str(mathjax))
    monkeypatch.setenv('SAGE_USE_CDNS', 'yes' if mode == 'cdn' else 'no')
    source = tmp_path / 'source'
    write(source / 'conf.py', f'''import runpy
globals().update(runpy.run_path({str(config)!r}))
''')
    write(source / 'index.rst', '''Mathematics
===========

Inline mathematics: :math:`x^2`.
''')
    output = tmp_path / 'html'
    sphinx(source, output)
    html = (output / 'index.html').read_text()
    assert str(mathjax) not in html
    if mode == 'installed':
        assert 'src="_static/tex-chtml.js' in html
        assert (output / '_static/tex-chtml.js').read_bytes() == (mathjax / 'tex-chtml.js').read_bytes()
        assert (output / '_static/output/chtml/fonts/test.woff').is_file()
    else:
        assert 'https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js' in html
    if mode == 'missing':
        before = (output / 'index.html').stat().st_mtime_ns
        assert 'no targets are out of date' in sphinx(source, output)
        assert (output / 'index.html').stat().st_mtime_ns == before

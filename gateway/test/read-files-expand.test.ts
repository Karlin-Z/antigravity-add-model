/**
 * read_files 虚拟工具的展开逻辑：网关只在存在 read_file 时下发它，
 * 下游必须无损展开为多个标准 read_file 调用，绝不能吞轮。
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ToolCapabilityRegistry } from '../src/tool-capabilities.js';
import { expandReadFiles, resolveReadFileParamKey } from '../src/engine.js';

test('read_files 数组参数按顺序展开为多个 read_file', () => {
  const expanded = expandReadFiles({ paths: ['a.ts', 'b.ts', 'c.ts'] }, 'Path');
  assert.deepEqual(expanded, [{ Path: 'a.ts' }, { Path: 'b.ts' }, { Path: 'c.ts' }]);
});

test('read_files 接受 JSON 字符串与单个路径字符串', () => {
  assert.deepEqual(expandReadFiles({ paths: '["a.ts","b.ts"]' }, 'Path'), [{ Path: 'a.ts' }, { Path: 'b.ts' }]);
  assert.deepEqual(expandReadFiles({ paths: 'a.ts' }, 'Path'), [{ Path: 'a.ts' }]);
});

test('read_files 去重、截断到 10 条并过滤空值', () => {
  const paths = ['a.ts', 'a.ts', '', '  ', ...Array.from({ length: 12 }, (_, index) => `f${index}.ts`)];
  const expanded = expandReadFiles({ paths }, 'Path');
  assert.equal(expanded.length, 10);
  assert.equal(expanded.filter(item => item.Path === 'a.ts').length, 1);
  assert.ok(expanded.every(item => typeof item.Path === 'string' && item.Path.length > 0));
});

test('read_files 空路径兜底成一个 read_file 而不是吞轮', () => {
  assert.deepEqual(expandReadFiles({ paths: [] }, 'Path'), [{ Path: '' }]);
  assert.deepEqual(expandReadFiles({}, 'Path'), [{ Path: '' }]);
  assert.deepEqual(expandReadFiles(undefined, 'Path'), [{ Path: '' }]);
});

test('路径参数名跟随本轮下发的 read_file schema', () => {
  const registry = new ToolCapabilityRegistry();
  registry.setDynamicTools({
    read_file: {
      description: 'Read a file',
      parameters: { type: 'object', properties: { AbsolutePath: { type: 'string' } }, required: ['AbsolutePath'] },
    },
  } as any);
  assert.equal(resolveReadFileParamKey(registry), 'AbsolutePath');
  // 无动态 schema 时回退到已知别名映射（view_file 的 AbsolutePath）。
  assert.equal(resolveReadFileParamKey(new ToolCapabilityRegistry()), 'AbsolutePath');
  assert.equal(resolveReadFileParamKey(undefined), 'Path');
});

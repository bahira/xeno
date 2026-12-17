/* driver for XL-generated code: xlc emits xl_run, never main. */
void xl_run(void);

int main(void) {
  xl_run();
  return 0;
}
